# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""``core.state.weights``: the weights of a worker (``state.weights@1``, stage2-contract.md §7).

Adapted from SGLang's model loading (``DefaultModelLoader``, ``DummyModelLoader``,
srt/model_loader/weight_utils.py, e838360; LICENSE.sglang). SGLang's parameters live in the
model; here they live in this state unit, so a reload of the model keeps them. The model declares
its parameters and registers its ``load_weights`` (the stacked-parameter mapping); ``load`` feeds
it ``safetensors_weights_iterator`` over the checkpoint, or fills dummy weights
(``initialize_dummy_weights``). ``refit`` loads a checkpoint again into the same tensors.

Asleep (``holder.sleep``), the declared tensors are on the meta device: they have shapes and no
memory, nothing is loaded, and nothing may run on them (the scheduler refuses requests, and
``core.plan`` records no graph). Waking reloads this unit, which loads the checkpoint again, as
vLLM's level-2 sleep does; contents a ``refit`` put there are gone then.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import safetensors
import torch

from core.context.resources import ResourceKind
from core.contracts.model import WeightDecl, WeightLoader
from unit.runtime.registry import Registry


META_DTYPES = MappingProxyType({"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32, "f64": torch.float64,
                                "fp8": torch.float8_e4m3fn, "fp8_e4m3": torch.float8_e4m3fn,
                                "i8": torch.int8, "u8": torch.uint8, "i32": torch.int32, "i64": torch.int64})


def safetensors_files(path: str) -> list[str]:
    """``DefaultModelLoader._prepare_weights`` for a local path: the file itself, or every
    ``*.safetensors`` of the directory but ``consolidated.safetensors`` when others exist."""
    if os.path.isfile(path):
        return [path]
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    files = [f for f in files if not f.endswith("consolidated.safetensors")] or files
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {path}")
    return files


_DIGEST_CHUNK_WORDS = 1 << 20  # 8 MiB per int64 chunk on CPU/GPU -> bounded scratch memory.
_DIGEST_K1 = 0x517CC1B727220A95  # Signed int64 odd mixing constant (< 2^63).
_DIGEST_K2 = 0x2545F4914F6CDD1D  # Signed int64 odd mixing constant (< 2^63).


def _snapshot_tensor_records(tensors: Mapping[str, torch.Tensor]) -> dict[str, bytes]:
    """Snapshot per-tensor deterministic checksum records over loaded weight tensors."""
    records: dict[str, bytes] = {}
    pos_cache: dict[torch.device, torch.Tensor] = {}
    for name in sorted(tensors):
        t = tensors[name]
        buf = bytearray(f"{name}:{tuple(t.shape)}:{t.dtype}\x00".encode())
        if t.numel() > 0 and t.device.type != "meta":
            raw = t.detach().contiguous().reshape(-1).view(torch.uint8)
            n = int(raw.numel())
            rem = n & 7
            if rem:
                pad = torch.zeros(8 - rem, dtype=torch.uint8, device=raw.device)
                raw = torch.cat((raw, pad), dim=0)
            words = raw.view(torch.int64)
            total_words = int(words.numel())
            dev = words.device
            buf.extend(struct.pack("<Q", n))
            base_pos = pos_cache.get(dev)
            if base_pos is None or int(base_pos.numel()) < min(total_words, _DIGEST_CHUNK_WORDS):
                base_pos = torch.arange(1, min(total_words, _DIGEST_CHUNK_WORDS) + 1, dtype=torch.int64, device=dev)
                pos_cache[dev] = base_pos
            for start in range(0, total_words, _DIGEST_CHUNK_WORDS):
                chunk = words[start : start + _DIGEST_CHUNK_WORDS]
                clen = int(chunk.numel())
                pos = base_pos[:clen] if start == 0 else base_pos[:clen] + start
                s1 = int(chunk.sum(dtype=torch.int64).item())
                s2 = int(((chunk ^ (pos * _DIGEST_K1)) * _DIGEST_K2).sum(dtype=torch.int64).item())
                s3 = int(((chunk * pos) ^ (chunk >> 17)).sum(dtype=torch.int64).item())
                buf.extend(struct.pack("<qqq", s1, s2, s3))
        records[name] = bytes(buf)
    return records


def _fold_tensor_records(records: Mapping[str, bytes]) -> str:
    h = hashlib.sha256()
    h.update(b"tensors-v1\x00")
    for name in sorted(records):
        h.update(records[name])
    return h.hexdigest()[:16]


def _tensor_content_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    """Fast, cross-instance deterministic full-content digest over loaded weight tensors.

    Computes exact wrapping 64-bit integer position-mixed checksums directly on each tensor's
    device (HBM speed on GPU, RAM speed on CPU, zero extra disk I/O, <= 8 MiB scratch) and
    folds all per-tensor checksums with SHA-256. Because two's-complement int64 addition,
    multiplication, XOR, and shifts are exact regardless of parallel reduction order, identical
    weights yield the exact same digest across CPU/CUDA and across different mount paths while
    flipping even a single byte in any weight tensor changes the digest.
    """
    return _fold_tensor_records(_snapshot_tensor_records(tensors))


def _dummy_content_digest(seed: int, decls: Mapping[str, WeightDecl]) -> str:
    h = hashlib.sha256()
    h.update(f"dummy-v1:{seed}\x00".encode())
    for name in sorted(decls):
        d = decls[name]
        h.update(f"{name}:{d.shape}:{d.format}\x00".encode())
    return h.hexdigest()[:16]


def safetensors_weights_iterator(hf_weights_files: Sequence[str], wants: Callable[[str], bool] | None = None,
                                 rows: Callable[[str], tuple[int, int] | None] | None = None
                                 ) -> Iterator[tuple[str, torch.Tensor]]:
    """Iterate over the weights in the model safetensor files; with ``wants``, only over the tensors
    whose names it takes, the others not read (a model cut to its first layers on a checkpoint of
    hundreds of GiB); with ``rows``, of a tensor it names only those rows (a rank's part of a table
    of tens of GiB)."""
    # An indexed override may coexist with its original under the very same tensor name.
    shards: dict[str, str] | None = None
    if len(hf_weights_files) > 1:
        index = os.path.join(os.path.dirname(hf_weights_files[0]), "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, "rb") as stream:
                shards = json.load(stream)["weight_map"]
    for st_file in hf_weights_files:
        with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:  # pyright: ignore[reportUnknownMemberType]
            for name in f.keys():  # noqa: SIM118
                if shards is not None and shards.get(name) != os.path.basename(st_file):
                    continue
                if wants is not None and not wants(name):
                    continue
                part = rows(name) if rows is not None else None
                if part is None:
                    yield name, f.get_tensor(name)
                    continue
                try:
                    yield name, f.get_slice(name)[part[0]:part[1]]  # pyright: ignore[reportUnknownMemberType]
                except Exception:  # noqa: BLE001 - a dtype the slices do not read: the whole tensor, cut here
                    yield name, f.get_tensor(name)[part[0]:part[1]]


def initialize_dummy_weights(params: Mapping[str, torch.Tensor], low: float = -1e-3, high: float = 1e-3,
                             seed: int = 1234) -> None:
    """Values in ``[low, high)`` from one seed per parameter, so they depend only on its size and
    dtype, not on the order or the partitioning."""
    for param in params.values():
        if torch.is_floating_point(param):
            generator = torch.Generator(device=param.device)
            generator.manual_seed(seed)
            if torch.finfo(param.dtype).bits < 16:
                tmp_param = param.to(torch.float16).uniform_(low, high, generator=generator)
                param.copy_(tmp_param.to(param.dtype))
            else:
                param.uniform_(low, high, generator=generator)
        else:
            param.zero_()  # restore the cold dummy contents after an in-place refit


@dataclass(frozen=True)
class Views:
    """``Binding``: the declared tensors under a prefix, with the prefix taken off."""

    store: WeightStore
    prefix: str

    @property
    def generation(self) -> int:
        return self.store.generation

    def buffers(self) -> Mapping[str, torch.Tensor]:
        p = self.prefix
        return {name[len(p):]: t for name, t in self.store.tensors.items() if name.startswith(p)}


@dataclass
class WeightStore:
    """``state.weights@1``."""

    platform: Any
    path: str
    seed: int
    decls: dict[str, WeightDecl] = field(default_factory=dict[str, WeightDecl])
    tensors: dict[str, torch.Tensor] = field(default_factory=dict[str, torch.Tensor])
    buffers_: dict[str, Any] = field(default_factory=dict[str, Any])
    filled: set[str] = field(default_factory=set[str])
    loaders: Registry[WeightLoader] = field(default_factory=lambda: Registry[WeightLoader]("weights.loaders"))
    generation: int = 0
    loads: int = 0
    fills: int = 0
    """How many times the contents were written (``fill``), a refit's abort too; unlike ``loads`` never
    put back. What a model derives from the contents in place (a row order, where EPLB put an
    expert) is derived again when it changes."""
    loaded_from: str = ""
    source: str = ""
    """What ``fill`` last read: a checkpoint path, or ``""`` for the dummy weights."""
    _content_digest: str = ""
    """Lazily computed deterministic content digest over loaded weight tensors (0 startup cost when unused)."""
    _filtered_digests: dict[tuple[str, ...], str] = field(default_factory=dict[tuple[str, ...], str])
    """Lazily computed digests excluding specified weight prefixes for heterogeneous PD."""
    _tensor_records: dict[str, bytes] = field(default_factory=dict[str, bytes])
    """Per-tensor canonical checksums snapshotted at ``fill()`` before any in-place kernel layout swizzling."""
    asleep: bool = False
    """``holder.sleep``: declared tensors take no memory (the meta device), and nothing is loaded."""

    @property
    def content_digest(self) -> str:
        """Lazy cross-instance deterministic digest of loaded weight contents (zero disk re-read)."""
        if not self.loads or self.asleep:
            return ""
        if not self._content_digest:
            if self.source and self._tensor_records:
                self._content_digest = _fold_tensor_records(self._tensor_records)
            elif self.source and self.tensors:
                self._content_digest = _tensor_content_digest(self.tensors)
            elif self.tensors:
                self._content_digest = _dummy_content_digest(self.seed, self.decls)
        return self._content_digest

    @content_digest.setter
    def content_digest(self, value: str) -> None:
        self._content_digest = value
        if not value:
            self._filtered_digests.clear()
            self._tensor_records.clear()

    def content_digest_excluding(self, prefixes: Sequence[str] = ()) -> str:
        """Lazy deterministic digest over loaded weights excluding names starting with ``prefixes``."""
        if not self.loads or self.asleep:
            return ""
        norm = tuple(sorted({str(p) for p in prefixes if p}))
        if not norm:
            return self.content_digest
        cached = self._filtered_digests.get(norm)
        if cached:
            return cached
        if self.source and self._tensor_records:
            kept_rec = {k: v for k, v in self._tensor_records.items() if not k.startswith(norm)}
            digest = _fold_tensor_records(kept_rec)
        elif self.source and self.tensors:
            kept = {k: v for k, v in self.tensors.items() if not k.startswith(norm)}
            digest = _tensor_content_digest(kept)
        elif self.tensors:
            kept_decls = {k: v for k, v in self.decls.items() if not k.startswith(norm)}
            digest = _dummy_content_digest(self.seed, kept_decls)
        else:
            digest = ""
        if digest:
            self._filtered_digests[norm] = digest
        return digest

    @property
    def version(self) -> str:
        """Which contents: ``"<n>:<path>"`` after the ``n``-th load, ``"<n>:dummy:<seed>"`` for dummy ones."""
        return f"{self.loads}:{self.loaded_from}" if self.loads else ""

    def declare(self, decls: Sequence[WeightDecl], *,
                allocate: Callable[[WeightDecl], torch.Tensor | None] | None = None) -> None:
        """The model's complete set of weights: a name declared before and not in ``decls`` is dropped,
        and a changed one is allocated again. A model may supply storage for weights shared over a
        device group; refit writes it in place."""
        decls = list(decls)
        seen: set[str] = set()
        for d in decls:
            if d.name in seen:
                raise ValueError(f"duplicate weight declaration {d.name!r}")
            seen.add(d.name)
        removed = [name for name in self.decls if name not in seen]
        changed = [d for d in decls if self.decls.get(d.name) != d]
        if not removed and not changed:
            return
        existing = bool(self.decls)
        if self.source and existing:
            safetensors_files(self.source)  # verify recovery before releasing the only copy
        self.filled.clear()
        self.content_digest = ""
        for name in [*removed, *(d.name for d in changed)]:
            self.tensors.pop(name, None)
            self.decls.pop(name, None)
            if name in self.buffers_:
                self.platform.free(self.buffers_.pop(name))
        if existing or self.generation:  # only the first allocation starts at generation zero
            self.generation += 1
        if not self.asleep:
            # As the state stores do: memory freed before (this store's, or that of the instances a
            # change unloaded) stays in PyTorch's cache, and these allocations would be cut out of
            # its blocks. A rollback after a failed reload then had the old weights pin the blocks
            # the failed attempt freed, and the old state pools no longer fit
            # (doc/framework-bugs/2026-11-13-a-weight-dtype-change-runs-out-of-memory-and-its-rollback-is-unconfirmed.md).
            torch.cuda.empty_cache()
        for d in changed:
            if self.asleep:
                self.tensors[d.name] = torch.empty(d.shape, dtype=META_DTYPES[d.format], device="meta")
            elif allocate is not None and (tensor := allocate(d)) is not None:
                self.tensors[d.name] = tensor
            else:
                buf = self.platform.alloc(0, 0, shape=d.shape, dtype=d.format)
                self.buffers_[d.name], self.tensors[d.name] = buf, self.platform.tensor(buf)
            self.decls[d.name] = d

    def register(self, loader: WeightLoader) -> Callable[[], None]:
        return self.loaders.register(loader)

    def load(self) -> None:
        if self.asleep or set(self.decls) <= self.filled:
            return
        self.fill(self.source if self.loads else self.path)

    def fill(self, path: str) -> None:
        """Every declared tensor from the checkpoint at ``path``, or dummy weights for ``""``."""
        if self.asleep:
            raise RuntimeError("the weights are asleep (holder.sleep): wake the engine first")
        if path:
            loaders = self.loaders.items()
            if len(loaders) != 1:
                raise RuntimeError(f"weights need exactly one registered loader, got {len(loaders)}")
            # A loader that is a model's method may say which checkpoint tensors it reads (``wants_weight``),
            # and which rows of one (``weight_rows``).
            owner = getattr(loaders[0], "__self__", None)
            wants, rows = getattr(owner, "wants_weight", None), getattr(owner, "weight_rows", None)
            files = safetensors_files(path)
            self.filled.clear()  # loaders write in place: a partial write must reload on rollback
            self._content_digest = ""
            self._filtered_digests.clear()
            self._tensor_records.clear()
            loaded = loaders[0](safetensors_weights_iterator(files, wants, rows), self.tensors)
            missing = sorted(set(self.decls) - loaded)
            if missing:
                raise RuntimeError(f"the checkpoint at {path} has no weights for {missing[:8]}")
            self.loaded_from = path
            self._tensor_records = _snapshot_tensor_records(self.tensors) if self.tensors else {}
        else:
            self.filled.clear()
            self._content_digest = ""
            self._filtered_digests.clear()
            self._tensor_records.clear()
            initialize_dummy_weights(self.tensors, seed=self.seed)
            self.loaded_from = f"dummy:{self.seed}"
        self.source = path
        self.filled = set(self.decls)
        self.loads += 1
        self.fills += 1

    def bind(self, prefix: str) -> Views:
        return Views(self, prefix)

    def free(self) -> None:
        self.generation += 1
        for buf in self.buffers_.values():
            self.platform.free(buf)
        self.buffers_.clear()
        self.decls.clear()
        self.filled.clear()
        self.tensors.clear()
        self._content_digest = ""
        self._filtered_digests.clear()
        self._tensor_records.clear()


class Refit:
    """``refit``: new contents from a checkpoint, same tensors (so no graph records again).
    ``args``: ``{"path": ...}``, default the configured path. Prepare checks the path; execute
    loads it in place and keeps no copy; abort loads the previous contents again from where they
    came from (their checkpoint, or the dummy weights of the same seed). SGLang's
    ``update_weights_from_disk`` (model_runner_components/weight_updater.py) rolls back the same
    way, by loading again, so a refit needs no second copy of the weights in device memory."""

    def __init__(self, store: WeightStore) -> None:
        self.store = store
        self.path = ""
        self.previous: tuple[str, int, str] | None = None
        self._previous_digest: str = ""
        self._previous_filtered_digests: dict[tuple[str, ...], str] = {}

    def prepare(self, args: dict[str, Any]) -> None:
        self.path = str(args.get("path", self.store.path))
        if self.store.asleep:
            raise RuntimeError("the weights are asleep (holder.sleep): wake the engine first")
        safetensors_files(self.path)

    def execute(self, args: dict[str, Any]) -> None:
        s = self.store
        self.previous = (s.source, s.loads, s.loaded_from)
        self._previous_digest = s._content_digest
        self._previous_filtered_digests = dict(s._filtered_digests)
        s.fill(self.path)

    def commit(self) -> None:
        self.previous = None
        self._previous_digest = ""
        self._previous_filtered_digests.clear()

    def abort(self) -> None:
        if self.previous is not None:
            source, loads, loaded_from = self.previous
            self.store.fill(source)
            self.store.loads, self.store.loaded_from = loads, loaded_from
            self.store._content_digest = self._previous_digest
            self.store._filtered_digests = dict(self._previous_filtered_digests)
            self.previous = None
            self._previous_digest = ""
            self._previous_filtered_digests.clear()


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        self.store = WeightStore(ctx.platform, config["weights.path"], config["weights.dummy_seed"],
                                 asleep=config["holder.sleep"])
        self.model = {"model.path": config["model.path"], "model.hf_config": config["model.hf_config"],
                      "model.dtype": config["model.dtype"]}
        """The model config the parameters are declared from (and the state dtypes' ``auto``). Read here
        so that changing it reloads this unit, which ``core.deps`` refuses in place (§5.5.5)."""
        ctx.retire("weights", self.store.free, ResourceKind.BACKING)
        ctx.provide("state.weights@1", self.store)
        ctx.on_action("refit", Refit(self.store))
