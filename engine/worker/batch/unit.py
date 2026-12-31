# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""``worker.batch``: the persistent batch (``worker.batch@1``, stage2-contract.md §4.3).

Its tables follow a hybrid req-to-token pool layout (adapted from SGLang's ``HybridReqToTokenPool``,
srt/mem_cache/memory_pool.py, e838360; LICENSE.sglang): ``req_to_token``
``[rows + 1, max_context_len]`` int32 token slots, with a padding row at index 0, and per slot kind
a ``slots.<kind>`` row -> item mapping. Row ``r`` of the scheduler's records is index ``r + 1``,
and item ``i`` is page or slot ``i + 1`` (0 is padding). The rows themselves and their sampling
parameters are what the scheduler sent (``RowDelta``); the tokens sampled last, which
``from_previous`` names, are kept on the device.
"""

from __future__ import annotations

from core.context.resources import ResourceKind

import logging
from array import array
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

import torch

from core.contracts.records import BatchPlan, RowDelta, StateAssign, StateOps
from core.contracts.sampling import SamplingParams

if TYPE_CHECKING:
    from core.contracts.plan import AsyncSpecBatch

DEFAULT_PAGED_KIND = "kv.paged"
"""Default kind whose items are pages of ``page_size`` token slots; additional paged kinds can be
registered via ``PersistentBatch.register_paged``. Every non-paged kind is one item per row."""


def on_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Host ``values`` on ``device`` without waiting for the work queued there: from pinned memory,
    ``non_blocking``, as SGLang's ``ForwardBatch`` copies its inputs. A blocking copy would wait
    for the step still running, and so would the next step's preparation."""
    if device.type != "cuda":
        return values.to(device)
    return values.pin_memory().to(device, non_blocking=True)


class _BatchUploadRing:
    """Persistent 16-slot H2D staging ring for ``PersistentBatch`` state and token-index updates.

    Two independent event rings guard the host and device ends of each slot:
    - ``copied[slot]`` is recorded right after ``dev.copy_(host, non_blocking=pin_host)`` on
      ``self.stream`` and protects ``self.host[slot]`` (host pinned staging).
    - ``consumed[slot]`` is recorded via ``record_consumed(slot)`` after the GPU consumer kernel
      (``assign_pages``, ``req_to_token`` scatter, ``slots.*`` update, or ``last_token`` update) has
      been enqueued on ``self.stream``, protecting ``self.device[slot]`` on wrap-around even if
      ``copied[slot]`` has already passed while the consumer is still blocked. Same-stream consumers
      are additionally serialized by CUDA stream FIFO order; any cross-stream consumer must first
      ``consumer_stream.wait_event(copied[slot])`` and record ``record_consumed(slot, consumer_stream)``.
    """

    SLOTS = 16
    MIN_SLOT_I64 = 8192  # 64 KiB per slot (~16K int32 page IDs = >1M KV tokens per step)

    def __init__(
        self,
        stream: Any,
        device: torch.device,
        slot_i64: int = MIN_SLOT_I64,
        *,
        copy_event_factory: Any = None,
        consume_event_factory: Any = None,
    ) -> None:
        self.stream = stream
        self.device_obj = device
        cap_i64 = max(int(slot_i64), self.MIN_SLOT_I64)
        self.slot_i64 = cap_i64
        self.slot_bytes = cap_i64 * 8
        self.ring_bytes = self.SLOTS * self.slot_bytes
        pin_host = device.type == "cuda"
        self.pin_host = pin_host
        self.host = torch.empty((self.SLOTS, cap_i64), dtype=torch.int64, pin_memory=pin_host)
        self.host_u8 = self.host.view(torch.uint8).numpy()
        self.device = torch.empty((self.SLOTS, cap_i64), dtype=torch.int64, device=device)
        mk_copy = copy_event_factory if copy_event_factory is not None else (torch.cuda.Event if pin_host else None)
        mk_cons = (
            consume_event_factory
            if consume_event_factory is not None
            else (copy_event_factory if copy_event_factory is not None else (torch.cuda.Event if pin_host else None))
        )
        self.copied: list[Any] = [mk_copy() for _ in range(self.SLOTS)] if mk_copy is not None else [None] * self.SLOTS
        self.consumed: list[Any] = [mk_cons() for _ in range(self.SLOTS)] if mk_cons is not None else [None] * self.SLOTS
        self._copied_recorded: list[bool] = [False] * self.SLOTS
        self._consumed_recorded: list[bool] = [False] * self.SLOTS
        self._copy_unknown: list[bool] = [False] * self.SLOTS
        self._consume_unknown: list[bool] = [False] * self.SLOTS
        self._sync_or_query_failed: bool = False
        self.cursor = 0

    def has_unknown_completion(self) -> bool:
        """True if H2D copy or consumer work has unrecorded or failed-query/sync completion state."""
        return self._sync_or_query_failed or any(self._copy_unknown) or any(self._consume_unknown)

    def _query_event(self, ev: Any) -> bool:
        try:
            return bool(ev.query())
        except BaseException:
            self._sync_or_query_failed = True
            raise

    def _sync_event(self, ev: Any) -> None:
        try:
            ev.synchronize()
        except BaseException:
            self._sync_or_query_failed = True
            raise

    def _next_slot(self) -> int:
        if self.has_unknown_completion():
            raise RuntimeError("upload ring is quarantined due to unknown completion state")
        slot = self.cursor % self.SLOTS
        if self.cursor >= self.SLOTS:
            if self._copied_recorded[slot]:
                ev_c = self.copied[slot]
                if ev_c is not None and not self._query_event(ev_c):
                    self._sync_event(ev_c)
                self._copied_recorded[slot] = False
            if self._consumed_recorded[slot]:
                ev_k = self.consumed[slot]
                if ev_k is not None and not self._query_event(ev_k):
                    self._sync_event(ev_k)
                self._consumed_recorded[slot] = False
        self.cursor += 1
        return slot

    def _submit_copy(self, dst_dev: torch.Tensor, src_host: torch.Tensor, slot: int) -> None:
        self._copy_unknown[slot] = True
        dst_dev.copy_(src_host, non_blocking=self.pin_host)
        ev = self.copied[slot]
        if ev is not None:
            ev.record(self.stream)
            self._copied_recorded[slot] = True
            self._copy_unknown[slot] = False
        elif not self.pin_host:
            self._copy_unknown[slot] = False

    def begin_consume(self, slot: int) -> None:
        if slot >= 0:
            self._consume_unknown[slot] = True

    def record_consumed(self, slot: int, stream: Any = None) -> None:
        if slot < 0:
            return
        ev = self.consumed[slot]
        if ev is not None:
            ev.record(self.stream if stream is None else stream)
            self._consumed_recorded[slot] = True
            self._consume_unknown[slot] = False
        elif not self.pin_host:
            self._consume_unknown[slot] = False

    def is_idle(self) -> bool:
        if self.has_unknown_completion():
            return False
        limit = min(self.cursor, self.SLOTS)
        for i in range(limit):
            if self._copied_recorded[i]:
                ev_c = self.copied[i]
                if ev_c is not None and not self._query_event(ev_c):
                    return False
            if self._consumed_recorded[i]:
                ev_k = self.consumed[i]
                if ev_k is not None and not self._query_event(ev_k):
                    return False
        return True

    def drain(self) -> None:
        limit = min(self.cursor, self.SLOTS)
        for i in range(limit):
            if self._copied_recorded[i]:
                ev_c = self.copied[i]
                if ev_c is not None and not self._query_event(ev_c):
                    self._sync_event(ev_c)
                self._copied_recorded[i] = False
            if self._consumed_recorded[i]:
                ev_k = self.consumed[i]
                if ev_k is not None and not self._query_event(ev_k):
                    self._sync_event(ev_k)
                self._consumed_recorded[i] = False
        if self.has_unknown_completion():
            raise RuntimeError("upload ring has in-flight work with unknown completion state")

    def upload_packet_and_ids_i32(self, header: array[int], ids_bytes: bytes | memoryview) -> tuple[torch.Tensor, int]:
        hdr_mv = memoryview(header).cast("B")
        ids_mv = memoryview(ids_bytes).cast("B")
        hdr_nbytes = len(hdr_mv)
        ids_nbytes = len(ids_mv)
        total_nbytes = hdr_nbytes + ids_nbytes
        total_i32 = total_nbytes // 4
        slot = self._next_slot()
        dst_u8 = memoryview(self.host_u8[slot])
        dst_u8[:hdr_nbytes] = hdr_mv
        dst_u8[hdr_nbytes:total_nbytes] = ids_mv
        host_i32 = self.host[slot].view(torch.int32)[:total_i32]
        dev_i32 = self.device[slot].view(torch.int32)[:total_i32]
        self._submit_copy(dev_i32, host_i32, slot)
        return dev_i32, slot

    def upload_bytes_i32(self, raw_bytes: bytes | memoryview, count: int) -> tuple[torch.Tensor, int]:
        nbytes = count * 4
        slot = self._next_slot()
        memoryview(self.host_u8[slot])[:nbytes] = memoryview(raw_bytes).cast("B")[:nbytes]
        host_i32 = self.host[slot].view(torch.int32)[:count]
        dev_i32 = self.device[slot].view(torch.int32)[:count]
        self._submit_copy(dev_i32, host_i32, slot)
        return dev_i32, slot

    def upload_packet_and_ids_i64(self, header: array[int], ids_bytes: bytes | memoryview) -> tuple[torch.Tensor, int]:
        hdr_mv = memoryview(header).cast("B")
        ids_mv = memoryview(ids_bytes).cast("B")
        hdr_nbytes = len(hdr_mv)
        ids_nbytes = len(ids_mv)
        total_nbytes = hdr_nbytes + ids_nbytes
        total_i64 = total_nbytes // 8
        slot = self._next_slot()
        dst_u8 = memoryview(self.host_u8[slot])
        dst_u8[:hdr_nbytes] = hdr_mv
        dst_u8[hdr_nbytes:total_nbytes] = ids_mv
        host_i64 = self.host[slot, :total_i64]
        dev_i64 = self.device[slot, :total_i64]
        self._submit_copy(dev_i64, host_i64, slot)
        return dev_i64, slot

    def upload_bytes_i64(self, raw_bytes: bytes | memoryview, count: int) -> tuple[torch.Tensor, int]:
        nbytes = count * 8
        slot = self._next_slot()
        memoryview(self.host_u8[slot])[:nbytes] = memoryview(raw_bytes).cast("B")[:nbytes]
        host_i64 = self.host[slot, :count]
        dev_i64 = self.device[slot, :count]
        self._submit_copy(dev_i64, host_i64, slot)
        return dev_i64, slot

    def upload_i64_triples(self, spans: Sequence[tuple[int, int, int]]) -> tuple[torch.Tensor, int]:
        k = len(spans)
        flat = array("q")
        for a, b, c in spans:
            flat.append(a)
            flat.append(b)
            flat.append(c)
        n_i64 = 3 * k
        nbytes = n_i64 * 8
        slot = self._next_slot()
        memoryview(self.host_u8[slot])[:nbytes] = memoryview(flat).cast("B")
        host_view = self.host[slot, :n_i64].view(k, 3)
        dev_view = self.device[slot, :n_i64].view(k, 3)
        self._submit_copy(dev_view, host_view, slot)
        return dev_view, slot

    def upload_i64_pair(self, first: Sequence[int], second: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor, int]:
        n = len(first)
        nbytes_half = n * 8
        slot = self._next_slot()
        dst_u8 = memoryview(self.host_u8[slot])
        dst_u8[:nbytes_half] = array("q", first).tobytes()
        dst_u8[nbytes_half : 2 * nbytes_half] = array("q", second).tobytes()
        host_2xn = self.host[slot, : 2 * n].view(2, n)
        dev_2xn = self.device[slot, : 2 * n].view(2, n)
        self._submit_copy(dev_2xn, host_2xn, slot)
        return dev_2xn[0], dev_2xn[1], slot

    def upload_i64_1d(self, values: Sequence[int]) -> tuple[torch.Tensor, int]:
        n = len(values)
        nbytes = n * 8
        slot = self._next_slot()
        memoryview(self.host_u8[slot])[:nbytes] = array("q", values).tobytes()
        host_1d = self.host[slot, :n]
        dev_1d = self.device[slot, :n]
        self._submit_copy(dev_1d, host_1d, slot)
        return dev_1d, slot


@dataclass
class Row:
    request: int
    sampling: SamplingParams
    ids: dict[str, list[int]] = field(default_factory=dict[str, list[int]])
    has_previous: bool = False
    """A token was sampled for the row since it was added: ``from_previous`` may name it."""
    committed: int | None = None
    """Speculation: where its last step left the row; the scheduler knows less while steps are in flight."""
    has_drafts: bool = False
    """Speculation: ``spec.drafts`` and ``spec.hidden`` hold the row's own, from its last step."""


@dataclass(frozen=True)
class Tables:
    """``Binding``."""

    generation: int
    tensors: Mapping[str, torch.Tensor]

    def buffers(self) -> Mapping[str, torch.Tensor]:
        return self.tensors


@dataclass
class PersistentBatch:
    """``worker.batch@1``."""

    platform: Any
    max_rows: int
    max_context_len: int
    page_size: int
    rows: dict[int, Row] = field(default_factory=dict[int, Row])
    tensors: dict[str, torch.Tensor] = field(default_factory=dict[str, torch.Tensor])
    allocated: list[Any] = field(default_factory=list[Any])
    spec: tuple[int, int, str] | None = None
    """What ``prepare_spec`` last made the speculation tables for."""
    spec_buffers: list[Any] = field(default_factory=list[Any])
    generation: int = 0
    rebuilt: bool = True
    """Built, or left half changed by a step that failed (``invalidate``), and not yet given a full
    delta: it refuses every other one (``Resync``)."""
    track_kinds: tuple[str, ...] = ()
    tracks: dict[str, tuple[list[int], list[int], list[int]]] = field(
        default_factory=dict[str, tuple[list[int], list[int], list[int]]])
    """The step's ``StateOps.track`` per kind: rows, destination items, positions."""
    _page_cols: tuple[torch.device, torch.dtype, torch.Tensor] | None = None
    paged_kinds: set[str] = field(default_factory=lambda: {DEFAULT_PAGED_KIND})
    """State kinds backed by ``req_to_token`` pages (request-lifetime kinds)."""
    _named_buffers: dict[str, Any] = field(default_factory=dict[str, Any])
    _slot_dtypes: dict[str, str] = field(default_factory=dict[str, str])
    _paged_capacities: dict[str, int] = field(default_factory=dict[str, int])
    _paged_dtype: str = "i32"
    _expand_pages_on_device: bool = False
    fast_assign_ring: bool = False
    triton_all_page_assign: bool = False
    max_retired_bytes: int = 16 * 1024 * 1024
    _upload_rings: dict[Any, _BatchUploadRing] = field(default_factory=dict[Any, _BatchUploadRing])
    _retired_rings: list[_BatchUploadRing] = field(default_factory=list[_BatchUploadRing])
    _quarantined_rings: list[_BatchUploadRing] = field(default_factory=list[_BatchUploadRing])
    _ring_poisoned: bool = False
    _ring_quarantine_events: int = 0
    _copy_event_factory: Any = None
    _consume_event_factory: Any = None
    _assign_pages_fn: Callable[..., None] | None = None
    _kv_assign_calls_lt64: int = 0
    _kv_assign_calls_ge64: int = 0
    _kv_assign_pages_total: int = 0
    _kv_last_step_pages: int = 0
    _kv_triton_calls: int = 0
    _kv_fallback_calls: int = 0
    _slot_assign_calls: int = 0
    _peak_retired_ring_bytes: int = 0
    _peak_quarantined_ring_bytes: int = 0
    _peak_total_ring_bytes: int = 0
    _retired_budget_waits: int = 0

    def __post_init__(self) -> None:
        if self.page_size <= 0 or (1 << 63) // self.page_size - 1 < 1:
            raise ValueError(f"page_size={self.page_size} is outside the positive int64 slot range")
        # +1 padding row at index 0: padded batches read and write there harmlessly.
        self._alloc("req_to_token", (self.max_rows + 1, self.max_pages * self.page_size), self._paged_dtype)
        self._alloc("last_token", (self.max_rows + 1,), "i64")
        self._expand_pages_on_device = self.tensors["req_to_token"].is_cuda and find_spec("triton") is not None

    def register_paged(self, kind: str) -> None:
        """Mark ``kind`` as a paged state kind stored in ``req_to_token``."""
        if not self.rows:
            for stale in list(self._paged_capacities):
                if stale != kind:
                    del self._paged_capacities[stale]
                    self.paged_kinds.discard(stale)
        self.paged_kinds.add(kind)

    def set_paged_kinds(self, kinds: Sequence[str]) -> None:
        """Replace the active paged state kinds stored in ``req_to_token``."""
        active = set(kinds)
        for stale in list(self._paged_capacities):
            if stale not in active:
                del self._paged_capacities[stale]
        self.paged_kinds = active if active else {DEFAULT_PAGED_KIND}
        max_i32 = (1 << 31) // self.page_size - 1
        if not self.rows and all(c <= max_i32 for c in self._paged_capacities.values()):
            self._paged_dtype = "i32"
            self._set_index_dtype("req_to_token", "i32")

    def ensure_capacity(self, kind: str, capacity: int) -> None:
        """Size ``req_to_token`` or ``slots.<kind>`` index width (``int32`` vs ``int64``) for ``capacity``."""
        width = self.page_size if kind in self.paged_kinds else 1
        max_i64 = (1 << 63) // width - 1
        if capacity < 0 or capacity > max_i64:
            raise ValueError(f"{kind} capacity {capacity} outside int64 slot range [0, {max_i64}]")
        max_i32 = (1 << 31) // width - 1
        if kind in self.paged_kinds:
            self._paged_capacities[kind] = capacity
            if capacity > max_i32:
                self._paged_dtype = "i64"
                self._set_index_dtype("req_to_token", "i64")
            elif not self.rows and all(c <= max_i32 for c in self._paged_capacities.values()):
                self._paged_dtype = "i32"
                self._set_index_dtype("req_to_token", "i32")
        else:
            if capacity > max_i32:
                self._slot_dtypes[kind] = "i64"
                self._set_index_dtype(f"slots.{kind}", "i64")
            elif not self.rows:
                self._slot_dtypes[kind] = "i32"
                self._set_index_dtype(f"slots.{kind}", "i32")

    def _active_ring_bytes(self) -> int:
        return sum(r.ring_bytes for r in self._upload_rings.values())

    def _retired_only_bytes(self) -> int:
        return sum(r.ring_bytes for r in self._retired_rings)

    def _quarantined_only_bytes(self) -> int:
        return sum(r.ring_bytes for r in self._quarantined_rings)

    def _update_ring_peaks(self) -> None:
        act = self._active_ring_bytes()
        ret = self._retired_only_bytes()
        quar = self._quarantined_only_bytes()
        if ret > self._peak_retired_ring_bytes:
            self._peak_retired_ring_bytes = ret
        if quar > self._peak_quarantined_ring_bytes:
            self._peak_quarantined_ring_bytes = quar
        tot = act + ret + quar
        if tot > self._peak_total_ring_bytes:
            self._peak_total_ring_bytes = tot

    def _quarantine_tainted_rings(self) -> None:
        found_tainted = False
        for key, ring in list(self._upload_rings.items()):
            if ring.has_unknown_completion():
                del self._upload_rings[key]
                self._quarantined_rings.append(ring)
                found_tainted = True
        kept_retired: list[_BatchUploadRing] = []
        for ring in self._retired_rings:
            if ring.has_unknown_completion():
                self._quarantined_rings.append(ring)
                found_tainted = True
            else:
                kept_retired.append(ring)
        self._retired_rings = kept_retired
        if found_tainted or self._quarantined_rings:
            latched_now = not self._ring_poisoned
            self._ring_poisoned = True
            self.fast_assign_ring = False
            if found_tainted:
                self._ring_quarantine_events += 1
            self._update_ring_peaks()
            if found_tainted or latched_now:
                logging.getLogger(__name__).warning(
                    "worker.batch: fast_assign_ring latched off for this process "
                    "(quarantined_rings=%d, quarantine_events=%d); state updates fall back to "
                    "per-step pin_memory uploads, so batch.fast_assign_ring no longer describes "
                    "the effective arm (see assign_stats()['fast_assign_ring_effective'])",
                    len(self._quarantined_rings),
                    self._ring_quarantine_events,
                )

    def _ring_for(self, device: torch.device, need_bytes: int) -> _BatchUploadRing:
        self._quarantine_tainted_rings()
        if self._ring_poisoned or self._quarantined_rings:
            raise RuntimeError("upload ring disabled due to quarantined unknown completion state")
        try:
            if self._retired_rings:
                still_busy: list[_BatchUploadRing] = []
                for idx, r in enumerate(self._retired_rings):
                    try:
                        idle = r.is_idle()
                    except BaseException:
                        still_busy.extend(self._retired_rings[idx:])
                        self._retired_rings = still_busy
                        raise
                    if not idle:
                        still_busy.append(r)
                self._retired_rings = still_busy
            stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
            key = stream if stream is not None else ("host", str(device))
            ring = self._upload_rings.get(key)
            if ring is None or ring.device_obj != device or ring.slot_bytes < need_bytes:
                retire_current = False
                if ring is not None and not ring.is_idle():
                    budget = max(0, int(self.max_retired_bytes))
                    ret_bytes = self._retired_only_bytes()
                    while self._retired_rings and (ret_bytes + ring.ring_bytes > budget):
                        oldest = self._retired_rings[0]
                        # Keep both `oldest` (in _retired_rings[0]) and `ring` (in _upload_rings[key])
                        # strongly referenced until oldest.drain() completes!
                        oldest.drain()
                        self._retired_rings.pop(0)
                        ret_bytes -= oldest.ring_bytes
                        self._retired_budget_waits += 1
                    if ret_bytes + ring.ring_bytes > budget:
                        # Keep `ring` in `_upload_rings[key]` until ring.drain() completes!
                        ring.drain()
                        self._retired_budget_waits += 1
                    else:
                        retire_current = True
                need_i64 = max(_BatchUploadRing.MIN_SLOT_I64, -(-max(need_bytes, 8) // 8))
                new_ring = _BatchUploadRing(
                    stream,
                    device,
                    need_i64,
                    copy_event_factory=self._copy_event_factory,
                    consume_event_factory=self._consume_event_factory,
                )
                if ring is not None and retire_current:
                    self._retired_rings.append(ring)
                self._upload_rings[key] = new_ring
                self._update_ring_peaks()
                return new_ring
            return ring
        finally:
            self._quarantine_tainted_rings()

    def drain_uploads(self) -> None:
        """Synchronize all in-flight H2D copy and device-consumer events while retaining active ring buffers."""
        self._quarantine_tainted_rings()
        try:
            for ring in list(self._upload_rings.values()):
                ring.drain()
            while self._retired_rings:
                self._retired_rings[0].drain()
                self._retired_rings.pop(0)
        finally:
            self._quarantine_tainted_rings()
        if self._ring_poisoned or self._quarantined_rings:
            raise RuntimeError("cannot drain quarantined upload ring with unknown completion state")

    def set_fast_assign_ring(self, enabled: bool) -> None:
        self._quarantine_tainted_rings()
        flag = bool(enabled)
        if flag and (self._ring_poisoned or self._quarantined_rings):
            self.fast_assign_ring = False
            raise RuntimeError("cannot enable fast_assign_ring: upload ring quarantined with unknown completion state")
        was_enabled = self.fast_assign_ring
        self.fast_assign_ring = flag
        if was_enabled and not flag:
            self.drain_uploads()

    def set_triton_all_page_assign(self, enabled: bool) -> None:
        self.triton_all_page_assign = bool(enabled)

    def set_max_retired_bytes(self, limit_bytes: int) -> None:
        self.max_retired_bytes = max(0, int(limit_bytes))

    def assign_stats(self) -> dict[str, int]:
        """Per-step & cumulative ``StateAssign`` counters, separate active/retired/quarantined/total ring
        byte stats, and the effective toggles: ``fast_assign_ring_effective`` diverges from the declared
        ``batch.fast_assign_ring`` once a quarantined ring latches it off (``ring_poisoned``)."""
        act = self._active_ring_bytes()
        ret = self._retired_only_bytes()
        quar = self._quarantined_only_bytes()
        return {
            "kv_assign_calls_lt64": self._kv_assign_calls_lt64,
            "kv_assign_calls_ge64": self._kv_assign_calls_ge64,
            "kv_assign_pages_total": self._kv_assign_pages_total,
            "kv_last_step_pages": self._kv_last_step_pages,
            "kv_triton_calls": self._kv_triton_calls,
            "kv_fallback_calls": self._kv_fallback_calls,
            "slot_assign_calls": self._slot_assign_calls,
            "active_ring_count": len(self._upload_rings),
            "active_ring_bytes": act,
            "retired_ring_count": len(self._retired_rings),
            "retired_ring_bytes": ret,
            "peak_retired_ring_bytes": self._peak_retired_ring_bytes,
            "quarantined_ring_count": len(self._quarantined_rings),
            "quarantined_ring_bytes": quar,
            "peak_quarantined_ring_bytes": self._peak_quarantined_ring_bytes,
            "peak_total_ring_bytes": self._peak_total_ring_bytes,
            "retired_budget_waits": self._retired_budget_waits,
            "fast_assign_ring_effective": int(self.fast_assign_ring),
            "triton_all_page_assign_effective": int(self.triton_all_page_assign),
            "ring_poisoned": int(self._ring_poisoned),
            "ring_quarantine_events": self._ring_quarantine_events,
        }

    @property
    def max_pages(self) -> int:
        """Pages of one row: whole pages for ``max_context_len`` tokens, so any request of at most
        that many tokens fits."""
        return -(-self.max_context_len // self.page_size)

    def _alloc(self, name: str, shape: tuple[int, ...], dtype: str) -> torch.Tensor:
        buf = self.platform.alloc(0, 0, shape=shape, dtype=dtype)
        self.allocated.append(buf)
        self._named_buffers[name] = buf
        self.tensors[name] = self.platform.tensor(buf)
        return self.tensors[name]

    def _set_index_dtype(self, name: str, dtype: str) -> None:
        old_t = self.tensors.get(name)
        target_torch = torch.int64 if dtype == "i64" else torch.int32
        if old_t is None or old_t.dtype == target_torch:
            return
        self.drain_uploads()
        new_buf = self.platform.alloc(0, 0, shape=tuple(old_t.shape), dtype=dtype)
        new_t = self.platform.tensor(new_buf)
        new_t.copy_(old_t)
        old_buf = self._named_buffers[name]
        idx = self.allocated.index(old_buf)
        self.allocated[idx] = new_buf
        self._named_buffers[name] = new_buf
        self.tensors[name] = new_t
        self.platform.free(old_buf)
        self.generation += 1

    @property
    def binding(self) -> Tables:
        return Tables(self.generation, dict(self.tensors))

    def check(self, delta: RowDelta, plan: BatchPlan) -> str:
        max_r = self.max_rows
        max_ctx = self.max_context_len
        d_toks = plan.draft_tokens if plan.phase == "decode" else 0
        if not delta.full and not len(delta.removed) and not delta.added:
            if self.rebuilt:
                return "the persistent batch was rebuilt (or a step failed after changing it) and waits for a full delta"
            rows_dict = self.rows
            for r_raw, p_raw, n_raw, prev_raw in zip(
                plan.rows.values(), plan.positions.values(), plan.num_tokens.values(), plan.from_previous.values(),
                strict=True,
            ):
                r = int(r_raw)
                if not 0 <= r < max_r:
                    raise ValueError("plan row is outside batch.max_rows")
                p = int(p_raw)
                if p + int(n_raw) > max_ctx:
                    raise ValueError("plan exceeds batch.max_context_len")
                row = rows_dict.get(r)
                if d_toks:
                    at = row.committed if prev_raw and row is not None and row.committed is not None else p
                    if at + d_toks > max_ctx:
                        raise ValueError(f"row {r}'s verify window from {at} exceeds batch.max_context_len")
                if row is None:
                    return f"row {r} is not in the persistent batch"
                if prev_raw and not row.has_previous:
                    return f"row {r} names its previous token, which this batch does not have"
            return ""
        if any(not 0 <= int(r) < max_r for r in plan.rows.values()):
            raise ValueError("plan row is outside batch.max_rows")
        if any(int(p) + int(n) > max_ctx
               for p, n in zip(plan.positions.values(), plan.num_tokens.values(), strict=True)):
            raise ValueError("plan exceeds batch.max_context_len")
        if d_toks:  # the verify window, from where each row is
            for r, p, prev in zip((int(x) for x in plan.rows.values()), plan.positions.values(),
                                  plan.from_previous.values(), strict=True):
                row = self.rows.get(r)
                at = row.committed if prev and row is not None and row.committed is not None else int(p)
                if at + d_toks > max_ctx:
                    raise ValueError(f"row {r}'s verify window from {at} exceeds batch.max_context_len")
        if self.rebuilt and not delta.full:
            return "the persistent batch was rebuilt (or a step failed after changing it) and waits for a full delta"
        known = set() if delta.full else set(self.rows)
        for r in (int(x) for x in delta.removed.values()):
            if r not in known:
                return f"row {r} is removed but not in the persistent batch"
            known.discard(r)
        added = {a.row for a in delta.added}
        known |= added
        for r, prev in zip((int(x) for x in plan.rows.values()), plan.from_previous.values(), strict=True):
            if r not in known:
                return f"row {r} is not in the persistent batch"
            if prev and (r in added or not self.rows[r].has_previous):
                return f"row {r} names its previous token, which this batch does not have"
        return ""

    def apply(self, delta: RowDelta, state: StateOps) -> None:
        self._kv_last_step_pages = 0
        if not delta.full and not len(delta.removed) and not delta.added and not state.assign:
            if state.track or state.copy:
                self._within_limits(delta, state)
            self.tracks = ({t.kind: ([int(x) for x in t.rows.values()], [int(x) for x in t.dst.values()],
                                     [int(x) for x in t.upto.values()]) for t in state.track}
                           if state.track else {})
            return
        widen_paged, widen_slots = self._within_limits(delta, state)
        if widen_paged:
            self._paged_dtype = "i64"
            self._set_index_dtype("req_to_token", "i64")
        for slot_kind in widen_slots:
            self._slot_dtypes[slot_kind] = "i64"
            self._set_index_dtype(f"slots.{slot_kind}", "i64")
        if delta.full:
            self.rows.clear()
            self.rebuilt = False
        for r in (int(x) for x in delta.removed.values()):
            del self.rows[r]
        for a in delta.added:
            self.rows[a.row] = Row(a.request, a.sampling)
        for assign in state.assign:
            self._assign_batch(assign)
        self.tracks = {t.kind: ([int(x) for x in t.rows.values()], [int(x) for x in t.dst.values()],
                                [int(x) for x in t.upto.values()]) for t in state.track}

    def track(self, kind: str) -> tuple[list[int], list[int], list[int]]:
        """This step's ``StateTrack`` of ``kind``: rows, destination items, positions."""
        return self.tracks.get(kind, ([], [], []))

    def track_grid(self) -> int:
        """Speculative commit uses one common restore boundary across the declared slot kinds."""
        grid = 0
        for kind in self.track_kinds:
            for upto in self.track(kind)[2]:
                if upto < 0:
                    if grid and grid != -upto:
                        raise ValueError("inconsistent snapshot grids in one step")
                    grid = -upto
        return grid

    def _within_limits(self, delta: RowDelta, state: StateOps) -> tuple[bool, list[str]]:
        """What ``apply`` cannot do, found before it changes anything: a row outside the batch,
        items for a row it does not have, more pages than one row holds, or item ids outside signed
        ``int64`` physical slot indexing. Returns which tables must widen to ``int64``."""
        active: set[int] = set() if delta.full else set(self.rows)
        pages: dict[tuple[int, str], int] = (
            {} if delta.full else {(r, k): len(ids) for r, row in self.rows.items()
                                   for k, ids in row.ids.items() if k in self.paged_kinds}
        )
        for r in (int(x) for x in delta.removed.values()):
            active.discard(r)
            for k in self.paged_kinds:
                pages.pop((r, k), None)
        for a in delta.added:
            if not 0 <= a.row < self.max_rows:
                raise ValueError(f"row {a.row} is outside the batch of {self.max_rows} rows")
            active.add(a.row)
            for k in self.paged_kinds:
                pages[(a.row, k)] = 0
        int_dtypes = ("u8", "i32", "i64")
        widen_paged = False
        widen_slots: list[str] = []
        for assign in state.assign:
            if (
                assign.rows.dtype not in int_dtypes
                or assign.offsets.dtype not in int_dtypes
                or assign.ids.dtype not in int_dtypes
            ):
                raise ValueError(f"StateAssign({assign.kind}) requires integer columns")
            r_vals = [int(x) for x in assign.rows.values()]
            offsets = [int(x) for x in assign.offsets.values()]
            if len(offsets) != len(r_vals) + 1:
                raise ValueError(f"StateAssign({assign.kind}) offsets length must equal len(rows) + 1")
            n_ids = len(assign.ids)
            is_paged = assign.kind in self.paged_kinds
            for i, r in enumerate(r_vals):
                if r not in active:
                    raise ValueError(f"row {r} is given {assign.kind} items but is not in the batch")
                a, b = offsets[i], offsets[i + 1]
                if a < 0 or b < a or b > n_ids:
                    raise ValueError(f"StateAssign({assign.kind}) slice [{a}:{b}] out of bounds for {n_ids} ids")
                if is_paged:
                    cur = pages.get((r, assign.kind), 0) + (b - a)
                    pages[(r, assign.kind)] = cur
                    if cur > self.max_pages:
                        raise ValueError(f"row {r} would hold {cur} pages of {self.page_size} tokens, more than "
                                         f"{self.max_context_len} tokens")
            if r_vals and offsets[-1] > offsets[0]:
                lo, hi = offsets[0], offsets[-1]
                width = self.page_size if is_paged else 1
                max_i64 = (1 << 63) // width - 1
                max_i32 = (1 << 31) // width - 1
                if assign.ids.dtype == "u8":
                    hi_val = max(memoryview(assign.ids.data)[lo:hi]) if max_i32 <= 256 else 0
                    lo_val = 0
                elif hi - lo <= 16:
                    code = "i" if assign.ids.dtype == "i32" else "q"
                    mv = memoryview(assign.ids.data).cast(code)[lo:hi]
                    lo_val = hi_val = int(mv[0])
                    for val in mv[1:]:
                        iv = int(val)
                        if iv < lo_val:
                            lo_val = iv
                        elif iv > hi_val:
                            hi_val = iv
                else:
                    step = 4 if assign.ids.dtype == "i32" else 8
                    tdtype = torch.int32 if assign.ids.dtype == "i32" else torch.int64
                    raw_slice = bytearray(memoryview(assign.ids.data)[lo * step:hi * step])
                    lo_t, hi_t = torch.frombuffer(raw_slice, dtype=tdtype).aminmax()
                    lo_val, hi_val = int(lo_t.item()), int(hi_t.item())
                if lo_val < 0 or hi_val >= max_i64:
                    raise ValueError(f"StateAssign({assign.kind}) id outside int64 slot range [0, {max_i64})")
                if hi_val >= max_i32:
                    if is_paged:
                        widen_paged = True
                    elif assign.kind not in widen_slots:
                        widen_slots.append(assign.kind)
        for track in state.track:
            if (
                track.rows.dtype not in int_dtypes
                or track.dst.dtype not in int_dtypes
                or track.upto.dtype not in int_dtypes
            ):
                raise ValueError(f"StateTrack({track.kind}) requires integer columns")
            t_rows = [int(x) for x in track.rows.values()]
            t_dst = [int(x) for x in track.dst.values()]
            t_upto = [int(x) for x in track.upto.values()]
            if not (len(t_rows) == len(t_dst) == len(t_upto)):
                raise ValueError(f"StateTrack({track.kind}) column lengths disagree")
            if any(r not in active for r in t_rows):
                raise ValueError(f"StateTrack({track.kind}) names a row not in the batch")
            t_width = self.page_size if track.kind in self.paged_kinds else 1
            t_max = (1 << 63) // t_width - 1
            if any(d < 0 or d >= t_max for d in t_dst):
                raise ValueError(f"StateTrack({track.kind}) dst id outside int64 slot range [0, {t_max})")
        for copy in state.copy:
            if copy.when not in ("before", "after"):
                raise ValueError(f"StateCopy({copy.kind}) has invalid timing {copy.when!r}")
            if copy.src.dtype not in int_dtypes or copy.dst.dtype not in int_dtypes:
                raise ValueError(f"StateCopy({copy.kind}) requires integer columns")
            c_src = [int(x) for x in copy.src.values()]
            c_dst = [int(x) for x in copy.dst.values()]
            if len(c_src) != len(c_dst):
                raise ValueError(f"StateCopy({copy.kind}) src and dst lengths disagree")
            c_width = self.page_size if copy.kind in self.paged_kinds else 1
            c_max = (1 << 63) // c_width - 1
            if any(s < 0 or s >= c_max for s in c_src) or any(d < 0 or d >= c_max for d in c_dst):
                raise ValueError(f"StateCopy({copy.kind}) id outside int64 slot range [0, {c_max})")
        return widen_paged, widen_slots

    def prepare(self, kinds: Sequence[str]) -> None:
        """Allocate slot tables before capture; never replace an existing table."""
        self.track_kinds = tuple(dict.fromkeys(k for k in kinds if k not in self.paged_kinds))
        for kind in kinds:
            name = f"slots.{kind}"
            if kind not in self.paged_kinds and name not in self.tensors:
                self._alloc(name, (self.max_rows + 1,), self._slot_dtypes.get(kind, "i32"))
                self.generation += 1

    def _page_arange(self, device: torch.device, dtype: torch.dtype = torch.int32) -> torch.Tensor:
        cur = self._page_cols
        if cur is None or cur[0] != device or cur[1] != dtype:
            cur = self._page_cols = (device, dtype, torch.arange(self.page_size, dtype=dtype, device=device))
        return cur[2]

    def _assign_batch(self, assign: StateAssign) -> None:
        min_triton_pages = 1 if self.triton_all_page_assign else 64
        use_dev_expand = self._expand_pages_on_device or self._assign_pages_fn is not None
        if use_dev_expand and assign.kind in self.paged_kinds and len(assign.ids) >= min_triton_pages:
            assign_fn = self._assign_pages_fn
            if assign_fn is None:
                from .page_assignment import assign_pages

                assign_fn = assign_pages

            offsets_v = assign.offsets.values()
            if len(offsets_v) < 2 or int(offsets_v[0]) == int(offsets_v[-1]):
                return
            lo_v, hi_v = int(offsets_v[0]), int(offsets_v[-1])
            use_i64_packet = False
            if assign.ids.dtype == "i32":
                ids_seq: memoryview | array[int] = memoryview(assign.ids.data).cast("i")
                ids_raw_bytes: bytes | memoryview = assign.ids.data
                base_offset = 0
            elif assign.ids.dtype == "u8":
                ids_seq = array("i", memoryview(assign.ids.data)[lo_v:hi_v])
                ids_raw_bytes = memoryview(ids_seq).cast("B")
                base_offset = lo_v
            else:
                mv_q = memoryview(assign.ids.data).cast("q")[lo_v:hi_v]
                raw_slice_q = bytearray(memoryview(assign.ids.data)[lo_v * 8:hi_v * 8])
                max_q = int(torch.frombuffer(raw_slice_q, dtype=torch.int64).amax().item())
                if max_q > (1 << 31) - 1:
                    use_i64_packet = True
                    ids_seq = mv_q
                    ids_raw_bytes = mv_q.cast("B")
                else:
                    ids_seq = array("i", mv_q)
                    ids_raw_bytes = memoryview(ids_seq).cast("B")
                base_offset = lo_v
            packet = array("q" if use_i64_packet else "i")
            longest = 0
            cu = 0
            for i, row in enumerate(assign.rows.values()):
                begin, end = int(offsets_v[i]), int(offsets_v[i + 1])
                if begin != end:
                    cnt = end - begin
                    rel_begin = begin - base_offset
                    held = self.rows[int(row)].ids.setdefault(assign.kind, [])
                    packet.extend((int(row) + 1, len(held), rel_begin, cnt))
                    held.extend(ids_seq[rel_begin:rel_begin + cnt])
                    cu += cnt
                    longest = max(longest, cnt)
            if longest:
                if cu < 64:
                    self._kv_assign_calls_lt64 += 1
                else:
                    self._kv_assign_calls_ge64 += 1
                self._kv_assign_pages_total += cu
                self._kv_last_step_pages += cu
                self._kv_triton_calls += 1
                nrows = len(packet) // 4
                table = self.tensors["req_to_token"]
                elem_bytes = 8 if use_i64_packet else 4
                pkt_dtype = torch.int64 if use_i64_packet else torch.int32
                if self.fast_assign_ring:
                    need_bytes = len(packet) * elem_bytes + len(ids_raw_bytes)
                    ring = self._ring_for(table.device, need_bytes)
                    try:
                        if use_i64_packet:
                            packed, slot = ring.upload_packet_and_ids_i64(packet, ids_raw_bytes)
                        else:
                            packed, slot = ring.upload_packet_and_ids_i32(packet, ids_raw_bytes)
                        ring.begin_consume(slot)
                        assign_fn(table, packed, nrows, longest, self.page_size)
                        ring.record_consumed(slot)
                    finally:
                        self._quarantine_tainted_rings()
                else:
                    packet.frombytes(ids_raw_bytes)
                    packed = on_device(torch.frombuffer(packet, dtype=pkt_dtype), table.device)
                    assign_fn(table, packed, nrows, longest, self.page_size)
            return
        r_list = [int(x) for x in assign.rows.values()]
        if not r_list:
            return
        offsets = [int(x) for x in assign.offsets.values()]
        if offsets[0] == offsets[-1]:
            return
        lo, hi = offsets[0], offsets[-1]
        id_code = "i" if assign.ids.dtype == "i32" else ("q" if assign.ids.dtype == "i64" else "B")
        ids = [int(x) for x in memoryview(assign.ids.data).cast(id_code)[lo:hi]]
        if assign.kind in self.paged_kinds:
            spans: list[tuple[int, int, int]] = []
            use_i64_ids = assign.ids.dtype == "i64" and max(ids) > (1 << 31) - 1
            packed_pages = array("q" if use_i64_ids else "i")
            raw_contiguous = (
                (assign.ids.dtype == ("i64" if use_i64_ids else "i32"))
                and bool(offsets) and offsets[0] == 0
            )
            cu = 0
            for i, r in enumerate(r_list):
                a, b = offsets[i] - lo, offsets[i + 1] - lo
                cnt = b - a
                held = self.rows[r].ids.setdefault(assign.kind, [])
                if cnt > 0:
                    if offsets[i] != cu:
                        raw_contiguous = False
                    spans.append(((r + 1) * self.max_pages + len(held), cnt, cu))
                    cu += cnt
                    held.extend(ids[a:b])
                    if not raw_contiguous:
                        packed_pages.extend(ids[a:b])
            if not cu:
                return
            if cu < 64:
                self._kv_assign_calls_lt64 += 1
            else:
                self._kv_assign_calls_ge64 += 1
            self._kv_assign_pages_total += cu
            self._kv_last_step_pages += cu
            self._kv_fallback_calls += 1
            r2t = self.tensors["req_to_token"]
            device = r2t.device
            elem_bytes = 8 if use_i64_ids else 4
            host_dtype = torch.int64 if use_i64_ids else torch.int32
            if self.fast_assign_ring:
                need_bytes = max(cu * elem_bytes, len(spans) * 24)
                ring = self._ring_for(device, need_bytes)
                raw_src: bytes | memoryview = (
                    assign.ids.data if raw_contiguous else memoryview(packed_pages).cast("B")
                )
                try:
                    if use_i64_ids:
                        pages_raw, slot_pages = ring.upload_bytes_i64(raw_src, cu)
                    else:
                        pages_raw, slot_pages = ring.upload_bytes_i32(raw_src, cu)
                    meta, slot_meta = ring.upload_i64_triples(spans)
                    ring.begin_consume(slot_pages)
                    ring.begin_consume(slot_meta)
                    pages_dev = (pages_raw.to(torch.int64) if r2t.dtype == torch.int64 else pages_raw) + 1
                    seq = torch.repeat_interleave(torch.arange(len(spans), device=device), meta[:, 1], output_size=cu)
                    flat_idx = meta[:, 0][seq] + torch.arange(cu, device=device) - meta[:, 2][seq]
                    r2t.view(-1, self.page_size)[flat_idx] = (
                        pages_dev[:, None] * self.page_size + self._page_arange(device, r2t.dtype)
                    )
                    ring.record_consumed(slot_pages)
                    ring.record_consumed(slot_meta)
                finally:
                    self._quarantine_tainted_rings()
            else:
                if raw_contiguous:
                    pages_host = torch.frombuffer(bytearray(assign.ids.data), dtype=host_dtype)[:cu]
                else:
                    pages_host = torch.tensor(list(packed_pages), dtype=host_dtype)
                pages_uploaded = on_device(pages_host, device)
                pages_dev = (pages_uploaded.to(torch.int64) if r2t.dtype == torch.int64 else pages_uploaded) + 1
                meta = on_device(torch.tensor(spans, dtype=torch.int64), device)
                seq = torch.repeat_interleave(torch.arange(len(spans), device=device), meta[:, 1], output_size=cu)
                flat_idx = meta[:, 0][seq] + torch.arange(cu, device=device) - meta[:, 2][seq]
                r2t.view(-1, self.page_size)[flat_idx] = (
                    pages_dev[:, None] * self.page_size + self._page_arange(device, r2t.dtype)
                )
            return
        name = f"slots.{assign.kind}"
        if name not in self.tensors:
            self.prepare((*self.track_kinds, assign.kind))
        last_val_by_row: dict[int, int] = {}
        for i, r in enumerate(r_list):
            a, b = offsets[i] - lo, offsets[i + 1] - lo
            if b > a:
                held = self.rows[r].ids.setdefault(assign.kind, [])
                held.extend(ids[a:b])
                last_val_by_row[r + 1] = ids[b - 1] + 1
        if last_val_by_row:
            self._slot_assign_calls += 1
            slot_rows = list(last_val_by_row.keys())
            slot_vals = list(last_val_by_row.values())
            buf = self.tensors[name]
            if self.fast_assign_ring:
                ring = self._ring_for(buf.device, len(slot_rows) * 16)
                try:
                    rows_dev, vals_dev, slot = ring.upload_i64_pair(slot_rows, slot_vals)
                    ring.begin_consume(slot)
                    buf[rows_dev] = vals_dev.to(buf.dtype)
                    ring.record_consumed(slot)
                finally:
                    self._quarantine_tainted_rings()
            else:
                pair = on_device(torch.tensor([slot_rows, slot_vals], dtype=torch.int64), buf.device)
                buf[pair[0]] = pair[1].to(buf.dtype)

    def ids(self, kind: str) -> Mapping[int, Sequence[int]]:
        return {r: row.ids.get(kind, []) for r, row in self.rows.items()}

    def prepare_spec(self, draft_tokens: int, hidden_size: int, dtype: str) -> None:
        """The speculation tables; kept when asked for the same again (a reloaded executor, or
        ``core.plan`` before it), made again when ``spec.num_draft_tokens`` or the model changed."""
        if draft_tokens < 1 or hidden_size < 1:
            raise ValueError(
                f"speculative buffers require draft_tokens >= 1 and hidden_size >= 1, got {(draft_tokens, hidden_size)}"
            )
        if self.spec == (draft_tokens, hidden_size, dtype):
            return
        new_drafts = self.platform.alloc(0, 0, shape=(self.max_rows + 1, draft_tokens - 1), dtype="i64")
        try:
            new_hidden = self.platform.alloc(0, 0, shape=(self.max_rows + 1, hidden_size), dtype=dtype)
        except BaseException:
            self.platform.free(new_drafts)
            raise
        for buf in self.spec_buffers:  # what graphs recorded over them went with the plan that had them
            self.allocated.remove(buf)
            self.platform.free(buf)
        self.allocated.extend((new_drafts, new_hidden))
        self._named_buffers["spec.drafts"] = new_drafts
        self._named_buffers["spec.hidden"] = new_hidden
        self.tensors["spec.drafts"] = self.platform.tensor(new_drafts)
        self.tensors["spec.hidden"] = self.platform.tensor(new_hidden)
        self.spec, self.spec_buffers = (draft_tokens, hidden_size, dtype), [new_drafts, new_hidden]
        self.generation += 1

    def committed(self, row: int) -> int | None:
        return self.rows[row].committed

    def has_drafts(self, row: int) -> bool:
        return self.rows[row].has_drafts

    def speculated(self, rows: Sequence[int], committed: Sequence[int]) -> None:
        for r, at in zip(rows, committed, strict=True):
            self.rows[r].committed, self.rows[r].has_drafts = at, True

    def sampling(self, rows: Sequence[int]) -> list[SamplingParams]:
        return [self.rows[r].sampling for r in rows]

    def has_row(self, row: int) -> bool:
        return row in self.rows

    def mark_previous(self, rows: Sequence[int]) -> None:
        for r in rows:
            self.rows[r].has_previous = True

    def record(self, rows: Sequence[int], tokens: torch.Tensor) -> None:
        if self.fast_assign_ring and rows and int(tokens.shape[0]) == len(rows):
            ring = self._ring_for(tokens.device, len(rows) * 8)
            try:
                index, slot = ring.upload_i64_1d([int(r) + 1 for r in rows])
                ring.begin_consume(slot)
                self.tensors["last_token"][index] = tokens.to(torch.int64)
                ring.record_consumed(slot)
            finally:
                self._quarantine_tainted_rings()
        else:
            index = on_device(torch.tensor(list(rows), dtype=torch.int64) + 1, tokens.device)
            self.tensors["last_token"][index] = tokens.to(torch.int64)
        self.mark_previous(rows)

    def record_dev(self, rows: Sequence[int], index_plus1: torch.Tensor, tokens: torch.Tensor) -> None:
        self.tensors["last_token"][index_plus1] = tokens.to(torch.int64)
        self.mark_previous(rows)

    def can_advance_spec(
        self,
        delta: RowDelta,
        plan: BatchPlan,
        state: StateOps | None,
        draft_tokens: int,
        pending_ub: Mapping[int, int],
        pending_drafts: AbstractSet[int],
        dev_seeded: AbstractSet[int],
    ) -> bool:
        """Whether every row in ``plan`` fits within ``max_context_len`` and mounted paged slots
        under the conservative upper bounds of unsettled speculative steps."""
        if delta.full or self.rebuilt or self.max_context_len <= 0:
            return False
        removed = {int(r) for r in delta.removed.values()} if len(delta.removed) else set()
        added = {a.row for a in delta.added} if delta.added else set()
        added_pages: dict[tuple[int, str], int] = {}
        if self.page_size > 0 and self.paged_kinds and state is not None:
            for assign in state.assign:
                if assign.kind not in self.paged_kinds:
                    continue
                offsets = [int(x) for x in assign.offsets.values()]
                for i, r_assign in enumerate(int(x) for x in assign.rows.values()):
                    cnt = offsets[i + 1] - offsets[i]
                    if cnt > 0:
                        key = (r_assign, assign.kind)
                        added_pages[key] = added_pages.get(key, 0) + cnt
        active_paged = [
            k for k in self.paged_kinds
            if self.page_size > 0 and (
                any(pk == k for _, pk in added_pages) or any(k in br.ids for br in self.rows.values())
            )
        ]
        for r_raw, p_raw, prev_raw in zip(plan.rows.values(), plan.positions.values(),
                                          plan.from_previous.values(), strict=True):
            r = int(r_raw)
            p = int(p_raw)
            prev = bool(prev_raw)
            if r in removed or r in added:
                return False
            row = self.rows.get(r)
            if row is None:
                return False
            if prev:
                if not (row.has_drafts or r in pending_drafts):
                    return False
                if not row.has_previous or r not in dev_seeded:
                    return False
                if r in pending_ub:
                    at_ub = pending_ub[r]
                elif row.committed is not None:
                    at_ub = int(row.committed)
                else:
                    return False
            else:
                if not row.has_drafts:
                    return False
                at_ub = p
            if at_ub + draft_tokens > self.max_context_len:
                return False
            for pk in active_paged:
                mounted_pages = len(row.ids.get(pk, ())) + added_pages.get((r, pk), 0)
                if at_ub + draft_tokens > mounted_pages * self.page_size:
                    return False
        return True

    def invalidate(self) -> None:
        """A step failed after ``apply`` changed the batch: what it holds no longer matches what the
        scheduler thinks it does (rows added, their last tokens not recorded). Until a full delta
        rebuilds it, every other step is refused (``Resync``), not run on the half-changed tables."""
        self.rebuilt = True

    def free(self) -> None:
        self.drain_uploads()
        self._upload_rings.clear()
        self.generation += 1
        for buf in self.allocated:
            self.platform.free(buf)
        self.allocated.clear()
        self._named_buffers.clear()
        self.tensors.clear()


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        self.batch = PersistentBatch(ctx.platform, config["batch.max_rows"], config["batch.max_context_len"],
                                     config["state.kv.page_size"])
        # Hook before engaging: a failed initial set must not also drop live updates, and it must
        # fail the load rather than pass as a committed optimization that never engaged.
        ctx.on_config("batch.fast_assign_ring", lambda value, b=self.batch: b.set_fast_assign_ring(bool(value)))
        ctx.on_config(
            "batch.triton_all_page_assign",
            lambda value, b=self.batch: b.set_triton_all_page_assign(bool(value)),
        )
        ctx.on_config(
            "batch.max_retired_ring_bytes",
            lambda value, b=self.batch: b.set_max_retired_bytes(int(value)),
        )
        self.batch.set_fast_assign_ring(bool(config["batch.fast_assign_ring"]))
        self.batch.set_triton_all_page_assign(bool(config["batch.triton_all_page_assign"]))
        self.batch.set_max_retired_bytes(int(config["batch.max_retired_ring_bytes"]))
        ctx.retire("batch tables", self.batch.free, ResourceKind.BACKING)
        ctx.provide("worker.batch@1", self.batch)


if TYPE_CHECKING:
    _: type[AsyncSpecBatch] = PersistentBatch
