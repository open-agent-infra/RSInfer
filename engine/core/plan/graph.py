"""Decode graphs: one per bucket of rows, recorded while the worker is paused, and what they were
recorded over. A graph is SGLang's ``DecodeCudaGraphRunner`` for one batch size: fixed inputs, the
rows padded to the bucket with the padding row, the whole forward replayed."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import torch

from core.contracts.columns import Column
from core.contracts.plan import (
    Backend,
    DevDraftBackend,
    DevSpecBackend,
    DraftChainBackend,
    DraftGraphLayout,
    FetchBackend,
    GreedyVerifyModel,
    PersistentBatch,
    PlanKey,
)
from core.contracts.records import BatchPlan
from core.contracts.tensor import Tensor
from platforms.base import StaleGraph
from unit.runtime.proxy import ServiceProxy, provision_of


def _unwrap(obj: Any) -> Any:
    return provision_of(obj).target() if isinstance(obj, ServiceProxy) else obj

DEFAULT_MAX_BUCKET = 64
"""Without ``plan.graph_buckets``, the largest bucket; larger steps run eagerly. On a SM100 with
the 64-layer model, steps of 16 to 64 rows that ran eagerly were 2.7 to 3.3 times slower than
replayed ones, and the buckets up to 64 kept 140 MiB more than those up to 8 (review of #51,
doc/evaluations/real-kernels-fused.md)."""

FIXED_EXTENT_MAX_BUCKET = 8
"""The same while a captured step runs a solution made for captured steps only (``CAPTURE``): a
stand-in over fixed extents for a kernel that reads the host, as the decode attention of
``kernels.torch_graph``. Its cost follows ``batch.max_context_len`` per lane, which more rows
than this did not win back (doc/evaluations/cuda-graph-review-fixes.md)."""


def default_buckets(rows: int, fixed_extent: bool) -> list[int]:
    """The buckets when none are configured. As SGLang's default decode sizes (1, 2, 4, 8, 12, then
    every 8th; ``generate_cuda_graph_batch_sizes``, e838360), up to ``batch.max_rows`` or
    ``DEFAULT_MAX_BUCKET`` and with that size itself, so that up to there a step of any size is
    replayed; over fixed extents, the powers of two."""
    if fixed_extent:
        return [1 << i for i in range(min(rows, FIXED_EXTENT_MAX_BUCKET).bit_length())]
    limit = min(rows, DEFAULT_MAX_BUCKET)
    return sorted({b for b in (1, 2, 4, 8, 12, *range(16, limit + 1, 8)) if b <= limit} | {limit})


def buckets(mode: str, values: Sequence[int], rows: int, budget: int, fixed_extent: bool) -> list[int]:
    if mode not in ("auto", "off", "required"):
        raise ValueError("plan.cuda_graph must be auto, off or required")
    if rows < 1 or budget <= 0:
        raise ValueError("batch.max_rows and plan.graph_memory_bytes must be positive")
    if any(type(b) is not int or not 0 < b <= rows for b in values) or len(set(values)) != len(values):
        raise ValueError("plan.graph_buckets must be distinct positive integers <= batch.max_rows")
    chosen = sorted(values) if values else default_buckets(rows, fixed_extent)
    if mode == "required" and chosen[-1] != rows:
        raise ValueError("required graphs must cover batch.max_rows; list its exact capacity in plan.graph_buckets")
    return chosen


def padding_row() -> BatchPlan:
    """A decode step of the padding row alone (row -1, on the stores' scratch items): a lane with
    a defined result while there are no requests. A bucket's other lanes are padding: what a
    kernel computes for a padded lane is undefined, and they all write the padding items."""
    return BatchPlan(Column.of("i32", [-1]), Column.of("i32", [1]), Column.of("i32", [0]),
                     Column.of("i64", [0]), Column.of("u8", [0]), "decode", 0)


def fetch_backends(backends: Sequence[Backend]) -> list[FetchBackend]:
    """Return the subset of ``backends`` implementing ``FetchBackend`` (precomputed off the hot path)."""
    out: list[FetchBackend] = []
    for backend in backends:
        target = provision_of(backend).target() if isinstance(backend, ServiceProxy) else backend
        if isinstance(target, FetchBackend):
            out.append(cast(FetchBackend, backend))
    return out


def fetch(backends: Sequence[Backend], input_ids: Tensor, positions: Tensor) -> None:
    """``FetchBackend.fetch`` of the backends that implement it: after ``prepare``, before the
    forward or the replay, outside the graph, with the step's inputs as the forward gets them."""
    for backend in fetch_backends(backends):
        backend.fetch(input_ids, positions)


def eager_padding_step(batch: PersistentBatch, model: Any, backends: Sequence[Backend], stores: Sequence[Any],
                       device: torch.device) -> None:
    """One eager decode step of the padding row, on the scratch items. What a kernel library
    allocates for all its steps (a workspace, a compiled module) is allocated here."""
    for store in stores:
        store.clear(store.scratch())
    for backend in backends:
        backend.prepare(batch, padding_row(), PlanKey("decode", 0))
    token = torch.zeros(1, dtype=torch.int64, device=device)
    fetch(backends, token, torch.zeros_like(token))
    with torch.inference_mode():
        model.forward(token, torch.zeros_like(token), torch.arange(1, device=device))
    for store in stores:
        store.clear(store.scratch())


class Dependencies:
    """What the graphs were recorded over, by address: the instances behind the services, the
    registrations of the kernel catalog, and one binding generation per provider (``Binding``)."""

    def __init__(self, services: Sequence[Any], bindings: Sequence[Callable[[], Any]], catalog: Any) -> None:
        self.provisions = [provision_of(s) for s in services]
        self.bindings = list(bindings)
        self.generations = [b().generation for b in bindings]
        self.catalog, self.version = catalog, catalog.version

    def valid(self) -> bool:
        # A provision carries the provider's instance and its revocation: a reloaded provider is
        # another instance, whatever its generation says.
        if any(p.revoked for p in self.provisions) or self.catalog.version != self.version:
            return False
        try:
            return all(b().generation == g for b, g in zip(self.bindings, self.generations, strict=True))
        except (KeyError, RuntimeError):
            return False  # a provider freed its buffers before its service was revoked


class GraphPlan:
    """``Plan`` for one decode bucket."""

    def __init__(self, size: int, device: torch.device, backends: Sequence[Backend]) -> None:
        self.size, self.backends = size, list(backends)
        self.fetchers = fetch_backends(self.backends)
        self.inputs = torch.zeros(size, dtype=torch.int64, device=device)
        self.positions = torch.zeros_like(self.inputs)
        self.last_index = torch.arange(size, device=device)
        self.output: torch.Tensor | None = None
        self.graph: Any = None
        self._batch_generation: int | None = None

    def run(self, batch: PersistentBatch, plan: BatchPlan, input_ids: Tensor, positions: Tensor,
            last_index: Tensor) -> Tensor:
        """The step's dependency check was ``PlanService.buckets``; this only replays."""
        if self._batch_generation is not None and batch.binding.generation != self._batch_generation:
            raise StaleGraph("persistent batch tables changed since decode graph capture")
        n = len(plan.rows)
        if plan.phase != "decode" or not 0 < n <= self.size or any(t != 1 for t in plan.num_tokens.values()):
            raise ValueError("a decode graph runs one token per row, at most its bucket of rows")
        for backend in self.backends:
            backend.prepare(batch, plan, PlanKey("decode", self.size))
        self.inputs[:n].copy_(input_ids)
        self.positions[:n].copy_(positions)
        if n < self.size:
            self.inputs[n:].zero_()
            self.positions[n:].zero_()
        for fetcher in self.fetchers:
            fetcher.fetch(self.inputs, self.positions)
        self.graph.replay()
        assert self.output is not None
        return self.output[:n]

    def close(self) -> None:
        if self.graph is not None:
            self.graph.close()
        self.graph, self.output, self._batch_generation = None, None, None

    def padded(self, batch: PersistentBatch, model: Any, stores: Sequence[Any]) -> torch.Tensor:
        """An eager forward of the bucket with the padding row in its first lane, from a cleared
        padding item. The backends allocate the bucket's fixed buffers here the first time,
        outside inference mode: every later step updates them in place."""
        for store in stores:
            store.clear(store.scratch())
        for backend in self.backends:
            backend.prepare(batch, padding_row(), PlanKey("decode", self.size))
        for fetcher in self.fetchers:
            fetcher.fetch(self.inputs, self.positions)
        with torch.inference_mode():
            return model.forward(self.inputs, self.positions, self.last_index)

    def capture(self, batch: PersistentBatch, model: Any, stores: Sequence[Any], recorder: Any) -> None:
        """Record the bucket's forward, after an eager one as the warm-up. A graph of one lane has
        no padded lane beside the padding row, so what it replays is defined: it must be the
        logits the same kernels gave eagerly."""
        with recorder.warmup():
            expected = self.padded(batch, model, stores).clone()
            for store in stores:
                store.clear(store.scratch())
        with torch.inference_mode(), recorder.capture() as graph:
            self.output = model.forward(self.inputs, self.positions, self.last_index)
        self.graph = graph
        self._batch_generation = batch.binding.generation
        with recorder.warmup():
            graph.replay()
        assert self.output is not None
        if self.size == 1:
            torch.testing.assert_close(self.output, expected, rtol=1e-3, atol=1e-3, msg=lambda m: (
                f"a decode graph replays other logits than the eager forward it recorded: {m}"))


def verify_padding_row(steps: int) -> BatchPlan:
    """A verify step of the padding row alone (doc/specs/mtp.md): ``steps`` tokens on the scratch items."""
    return BatchPlan(Column.of("i32", [-1]), Column.of("i32", [steps]), Column.of("i32", [0]),
                     Column.of("i64", []), Column.of("u8", [0]), "decode", 0, steps)


class VerifyGraphPlan:
    """A verify step for one bucket of rows (doc/specs/mtp.md): SGLang's decode graph runner in
    ``TARGET_VERIFY``, ``num_tokens_per_bs`` the step's D tokens a row; the target's logits (or
    greedy token predictions when the model implements ``GreedyVerifyModel``) and hidden states of
    every token. The rows are padded with the padding row, D tokens each."""

    def __init__(self, size: int, steps: int, device: torch.device, backends: Sequence[Backend]) -> None:
        self.size, self.steps, self.backends = size, steps, list(backends)
        self.inputs = torch.zeros(size * steps, dtype=torch.int64, device=device)
        self.positions = torch.zeros_like(self.inputs)
        self.every = torch.arange(size * steps, device=device)
        self.output: tuple[torch.Tensor, torch.Tensor] | None = None
        self.final_hidden: torch.Tensor | None = None
        self.greedy_in_graph: bool = False
        self.graph: Any = None
        self.extend: DraftExtendGraphPlan | None = None
        """The draft model's extend after this bucket's verify step, recorded after it."""
        self._dirty_tokens = size * steps
        self._batch_generation: int | None = None

    def run(self, batch: PersistentBatch, view: BatchPlan, input_ids: Tensor, positions: Tensor
            ) -> tuple[Tensor, Tensor]:
        if self._batch_generation is not None and batch.binding.generation != self._batch_generation:
            raise StaleGraph("persistent batch tables changed since verify graph capture")
        n = len(view.rows)
        if view.draft_tokens != self.steps or not 0 < n <= self.size:
            raise ValueError(f"a verify graph runs {self.steps} tokens a row, at most its bucket of {self.size} rows")
        for backend in self.backends:
            backend.prepare(batch, view, PlanKey("decode", self.size))
        tokens = n * self.steps
        if input_ids.data_ptr() != self.inputs.data_ptr() or not input_ids.is_contiguous():
            self.inputs[:tokens].copy_(input_ids)
        if positions.data_ptr() != self.positions.data_ptr() or not positions.is_contiguous():
            self.positions[:tokens].copy_(positions)
        if tokens < self._dirty_tokens:
            self.inputs[tokens:self._dirty_tokens].zero_()
            self.positions[tokens:self._dirty_tokens].zero_()
        self._dirty_tokens = tokens
        self.graph.replay()
        assert self.output is not None
        logits, hidden = self.output
        return logits[:tokens], hidden[:tokens]

    def run_dev(self, batch: PersistentBatch, rids: Sequence[int], idx_dev: Tensor, start_dev: Tensor,
                start_lb: Sequence[int], input_ids: Tensor, positions: Tensor) -> tuple[Tensor, Tensor] | None:
        if self._batch_generation is not None and batch.binding.generation != self._batch_generation:
            raise StaleGraph("persistent batch tables changed since verify graph capture")
        n = len(rids)
        if not 0 < n <= self.size:
            raise ValueError(f"a verify graph runs {self.steps} tokens a row, at most its bucket of {self.size} rows")
        for backend in self.backends:
            if not isinstance(_unwrap(backend), DevSpecBackend):
                return None
            if not cast(DevSpecBackend, backend).prepare_verify_graph_dev(
                batch, self.size, self.steps, rids, idx_dev, start_dev, start_lb
            ):
                return None
        tokens = n * self.steps
        if input_ids.data_ptr() != self.inputs.data_ptr() or not input_ids.is_contiguous():
            self.inputs[:tokens].copy_(input_ids)
        if positions.data_ptr() != self.positions.data_ptr() or not positions.is_contiguous():
            self.positions[:tokens].copy_(positions)
        if tokens < self._dirty_tokens:
            self.inputs[tokens:self._dirty_tokens].zero_()
            self.positions[tokens:self._dirty_tokens].zero_()
        self._dirty_tokens = tokens
        self.graph.replay()
        assert self.output is not None
        logits, hidden = self.output
        return logits[:tokens], hidden[:tokens]

    def run_padding(self, batch: PersistentBatch) -> None:
        """Replay this verify bucket on the padding row alone (for idle ranks matching a uniform bucket)."""
        for backend in self.backends:
            backend.prepare(batch, verify_padding_row(self.steps), PlanKey("decode", self.size))
        if self._dirty_tokens > 0:
            self.inputs[:self._dirty_tokens].zero_()
            self.positions[:self._dirty_tokens].zero_()
            self._dirty_tokens = 0
        self.graph.replay()

    def close(self) -> None:
        if self.extend is not None:
            self.extend.close()
        if self.graph is not None:
            self.graph.close()
        self.graph, self.output, self.final_hidden, self.extend = None, None, None, None
        self.greedy_in_graph = False
        self._dirty_tokens = self.size * self.steps
        self._batch_generation = None

    @staticmethod
    def _greedy_model(model: Any) -> GreedyVerifyModel | None:
        return cast(GreedyVerifyModel, model) if isinstance(_unwrap(model), GreedyVerifyModel) else None

    def padded(self, batch: PersistentBatch, model: Any, stores: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        for store in stores:
            store.clear(store.scratch())
        for backend in self.backends:
            backend.prepare(batch, verify_padding_row(self.steps), PlanKey("decode", self.size))
        # Not inference mode: FlashInfer's prefill wrapper allocates buffers at its first forward that
        # each later plan, outside inference mode, writes into.
        greedy_model = self._greedy_model(model)
        with torch.no_grad():
            if greedy_model is not None:
                pred_tokens, _final_h, target_ctx = greedy_model.forward_verify_greedy_and_hidden(
                    self.inputs, self.positions, self.every
                )
                return pred_tokens, target_ctx
            return model.forward_hidden(self.inputs, self.positions, self.every)

    def capture(self, batch: PersistentBatch, model: Any, stores: Sequence[Any], recorder: Any) -> None:
        """As ``GraphPlan.capture``: a warm-up eager forward, the capture, a replay. Not held to the eager
        logits: the padding row's D tokens all store their K/V in one slot (its row of ``req_to_token`` is
        the padding slot everywhere), which of them lands there is up to the device, eagerly as in the
        replay. A real row's tokens have slots of their own (tests/gpu: a replayed verify step is the
        eager one)."""
        greedy_model = self._greedy_model(model)
        self.greedy_in_graph = greedy_model is not None
        with recorder.warmup():
            self.padded(batch, model, stores)
            for store in stores:
                store.clear(store.scratch())
        with torch.inference_mode(), recorder.capture() as graph:
            if greedy_model is not None:
                pred_tokens, final_h, target_ctx = greedy_model.forward_verify_greedy_and_hidden(
                    self.inputs, self.positions, self.every
                )
                self.output = (pred_tokens, target_ctx)
                self.final_hidden = final_h
            else:
                self.output = model.forward_hidden(self.inputs, self.positions, self.every)
                self.final_hidden = None
        self.graph = graph
        self._batch_generation = batch.binding.generation
        with recorder.warmup():
            graph.replay()
        assert self.output is not None


def eager_verify_padding_step(batch: PersistentBatch, model: Any, backends: Sequence[Backend], stores: Sequence[Any],
                              device: torch.device, steps: int) -> None:
    """``eager_padding_step`` for speculation: one eager verify step of the padding row."""
    for store in stores:
        store.clear(store.scratch())
    for backend in backends:
        backend.prepare(batch, verify_padding_row(steps), PlanKey("decode", 0))
    tokens = torch.zeros(steps, dtype=torch.int64, device=device)
    pos = torch.arange(steps, device=device)
    with torch.no_grad():  # as VerifyGraphPlan.padded: the operators made here are planned later
        model.forward_hidden(tokens, pos, pos)
        greedy_model = VerifyGraphPlan._greedy_model(model)
        if greedy_model is not None:
            for store in stores:
                store.clear(store.scratch())
            for backend in backends:
                backend.prepare(batch, verify_padding_row(steps), PlanKey("decode", 0))
            greedy_model.forward_verify_greedy_and_hidden(tokens, pos, pos)
    for store in stores:
        store.clear(store.scratch())


class DraftGraphPlan:
    """The draft model's decode forward for one bucket of rows (doc/specs/mtp.md): one of the D - 2
    forwards of SGLang's ``EAGLEDraftCudaGraphRunner``, replayed for each of them, the attention
    backends prepared before every replay for that forward's positions (SGLang plans each forward's
    metadata before its replay too). The rows padded with the padding row, as a decode graph's."""

    def __init__(self, size: int, hidden_size: int, dtype: torch.dtype, device: torch.device,
                 backends: Sequence[Backend]) -> None:
        self.size, self.backends = size, list(backends)
        self.inputs = torch.zeros(size, dtype=torch.int64, device=device)
        self.positions = torch.zeros_like(self.inputs)
        self.hidden = torch.zeros(size, hidden_size, dtype=dtype, device=device)
        self.last_index = torch.arange(size, device=device)
        self.output: tuple[torch.Tensor, torch.Tensor] | None = None
        self.graph: Any = None
        self._dirty_from = size
        self._batch_generation: int | None = None

    def run(self, batch: PersistentBatch, view: BatchPlan, input_ids: Tensor, positions: Tensor,
            hidden: Tensor) -> tuple[Tensor, Tensor]:
        if self._batch_generation is not None and batch.binding.generation != self._batch_generation:
            raise StaleGraph("persistent batch tables changed since draft graph capture")
        n = len(view.rows)
        if view.phase != "decode" or view.draft_tokens or not 0 < n <= self.size \
                or any(t != 1 for t in view.num_tokens.values()):
            raise ValueError(f"a draft graph runs one token per row, at most its bucket of {self.size} rows")
        for backend in self.backends:
            backend.prepare(batch, view, PlanKey("decode", self.size))
        if input_ids.data_ptr() != self.inputs.data_ptr() or not input_ids.is_contiguous():
            self.inputs[:n].copy_(input_ids)
        if positions.data_ptr() != self.positions.data_ptr() or not positions.is_contiguous():
            self.positions[:n].copy_(positions)
        if hidden.data_ptr() != self.hidden.data_ptr() or not hidden.is_contiguous():
            self.hidden[:n].copy_(hidden)
        if n < self._dirty_from:
            self.inputs[n:self._dirty_from].zero_()
            self.positions[n:self._dirty_from].zero_()
            self.hidden[n:self._dirty_from].zero_()
        self._dirty_from = n
        self.graph.replay()
        assert self.output is not None
        logits, out = self.output
        return logits[:n], out[:n]

    def run_dev(self, batch: PersistentBatch, n: int, idx_dev: Tensor, input_ids: Tensor,
                positions: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor] | None:
        if self._batch_generation is not None and batch.binding.generation != self._batch_generation:
            raise StaleGraph("persistent batch tables changed since draft graph capture")
        if not 0 < n <= self.size:
            raise ValueError(f"a draft graph runs one token per row, at most its bucket of {self.size} rows")
        for backend in self.backends:
            if not isinstance(_unwrap(backend), DevDraftBackend):
                return None
            if not cast(DevDraftBackend, backend).prepare_draft_graph_dev(batch, self.size, idx_dev, positions):
                return None
        if input_ids.data_ptr() != self.inputs.data_ptr() or not input_ids.is_contiguous():
            self.inputs[:n].copy_(input_ids)
        if positions.data_ptr() != self.positions.data_ptr() or not positions.is_contiguous():
            self.positions[:n].copy_(positions)
        if hidden.data_ptr() != self.hidden.data_ptr() or not hidden.is_contiguous():
            self.hidden[:n].copy_(hidden)
        if n < self._dirty_from:
            self.inputs[n:self._dirty_from].zero_()
            self.positions[n:self._dirty_from].zero_()
            self.hidden[n:self._dirty_from].zero_()
        self._dirty_from = n
        self.graph.replay()
        assert self.output is not None
        logits, out = self.output
        return logits[:n], out[:n]

    def run_padding(self, batch: PersistentBatch) -> None:
        """Replay this draft bucket on the padding row alone (for idle ranks matching a uniform bucket)."""
        for backend in self.backends:
            backend.prepare(batch, padding_row(), PlanKey("decode", self.size))
        if self._dirty_from > 0:
            self.inputs[:self._dirty_from].zero_()
            self.positions[:self._dirty_from].zero_()
            self.hidden[:self._dirty_from].zero_()
            self._dirty_from = 0
        self.graph.replay()

    def close(self) -> None:
        if self.graph is not None:
            self.graph.close()
        self.graph, self.output, self._batch_generation = None, None, None
        self._dirty_from = self.size

    def padded(self, batch: PersistentBatch, model: Any, stores: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        for store in stores:
            store.clear(store.scratch())
        for backend in self.backends:
            backend.prepare(batch, padding_row(), PlanKey("decode", self.size))
        with torch.no_grad():  # as VerifyGraphPlan.padded
            return model.draft_forward(self.inputs, self.positions, self.hidden, self.last_index)

    def capture(self, batch: PersistentBatch, model: Any, stores: Sequence[Any], recorder: Any) -> None:
        """As ``GraphPlan.capture``, with the same check: one lane is the padding row alone, one token,
        so what it replays is defined and must be what the same kernels gave eagerly."""
        with recorder.warmup():
            expected = self.padded(batch, model, stores)[0].clone()
            for store in stores:
                store.clear(store.scratch())
        with torch.no_grad(), recorder.capture() as graph:
            self.output = model.draft_forward(self.inputs, self.positions, self.hidden, self.last_index)
        self.graph = graph
        self._batch_generation = batch.binding.generation
        with recorder.warmup():
            graph.replay()
        assert self.output is not None
        if self.size == 1:
            torch.testing.assert_close(self.output[0], expected, rtol=1e-3, atol=1e-3, msg=lambda m: (
                f"a draft graph replays other logits than the eager forward it recorded: {m}"))


class DraftChainGraphPlan:
    """All ``D - 2`` chain draft decode forwards fused into one CUDA graph per bucket.

    Updates each draft backend's fixed decode-graph layout buffers in-graph from ``req_to_token``
    and runs deterministic greedy argmax in-graph for each draft step so a speculative decode step
    performs one graph replay instead of ``D - 2`` per-step launches and host/copy boundaries."""

    def __init__(self, size: int, steps: int, device: torch.device, backends: Sequence[Backend]) -> None:
        if steps <= 2:
            raise ValueError(f"a draft chain graph requires draft_tokens > 2, got {steps}")
        if not backends:
            raise ValueError("a draft chain graph requires at least one draft backend")
        self.size, self.steps, self.backends = size, steps, list(backends)
        self.starts = torch.zeros(size, dtype=torch.int64, device=device)
        self._zero_pos = torch.zeros(size, dtype=torch.int64, device=device)
        self.last_index = torch.arange(size, dtype=torch.int64, device=device)
        self.out_drafts = torch.zeros((size, steps - 1), dtype=torch.int64, device=device)
        self._step0_logits: torch.Tensor | None = None
        self.graph: Any = None
        self._dirty_from = size
        self._batch_generation: int | None = None

    def _forward_chain(self, batch: PersistentBatch, model: Any) -> torch.Tensor:
        tables = batch.binding.buffers()
        req_to_token = tables["req_to_token"]
        r2t_contig = req_to_token.is_contiguous()
        r2t_flat = req_to_token.reshape(-1) if r2t_contig else req_to_token
        r2t_stride = int(req_to_token.shape[1])
        spec_drafts = tables["spec.drafts"]
        spec_hidden = tables["spec.hidden"]
        layouts: list[DraftGraphLayout] = []
        for backend in self.backends:
            if not isinstance(_unwrap(backend), DraftChainBackend):
                raise RuntimeError("DraftChainGraphPlan requires DraftChainBackend draft backends")
            layout = cast(DraftChainBackend, backend).draft_graph_layout(self.size)
            if layout is None:
                raise RuntimeError(f"draft backend has no graph layout for bucket {self.size}")
            if req_to_token.dtype == torch.int64 and layout.out_loc.dtype != torch.int64:
                raise ValueError(
                    f"draft backend out_loc buffer has dtype {layout.out_loc.dtype}, "
                    "but int64 req_to_token requires torch.int64"
                )
            layouts.append(layout)
        row_idx = layouts[0].row_indices
        token = spec_drafts.index_select(0, row_idx)[:, 0].contiguous()
        hidden = spec_hidden.index_select(0, row_idx)
        self.out_drafts[:, 0].copy_(token)
        active = row_idx.ne(0) if self.steps > 3 else None
        step0_logits: torch.Tensor | None = None
        for i in range(self.steps - 2):
            pos_i = self.starts if i == 0 else torch.where(active, self.starts + i, self._zero_pos)  # type: ignore[arg-type]
            if r2t_contig:
                out_loc = r2t_flat.index_select(0, row_idx.to(torch.int64) * r2t_stride + pos_i).to(torch.int64)
            else:
                out_loc = req_to_token[row_idx, pos_i].to(torch.int64)
            seq_lens = pos_i.to(torch.int32) + 1
            for m in layouts:
                m.out_loc.copy_(out_loc)
                m.token_seq_lens.copy_(seq_lens)
            logits, hidden = model.draft_forward(token, pos_i, hidden, self.last_index)
            if i == 0:
                step0_logits = logits
            token = logits.argmax(dim=-1)
            self.out_drafts[:, i + 1].copy_(token)
        assert step0_logits is not None
        return step0_logits

    def run_dev(self, batch: PersistentBatch, n: int, idx_dev: Tensor, start_dev: Tensor) -> Tensor | None:
        if self._batch_generation is not None and batch.binding.generation != self._batch_generation:
            raise StaleGraph("persistent batch tables changed since draft chain graph capture")
        if not 0 < n <= self.size:
            raise ValueError(f"a draft chain graph runs at most its bucket of {self.size} rows")
        for backend in self.backends:
            if not isinstance(_unwrap(backend), DraftChainBackend):
                return None
            if not cast(DraftChainBackend, backend).prepare_draft_chain_dev(batch, self.size, idx_dev):
                return None
        if start_dev.data_ptr() != self.starts.data_ptr() or not start_dev.is_contiguous():
            self.starts[:n].copy_(start_dev)
        if n < self._dirty_from:
            self.starts[n:self._dirty_from].zero_()
        self._dirty_from = n
        self.graph.replay()
        return self.out_drafts[:n]

    def run_padding(self, batch: PersistentBatch) -> None:
        """Replay this draft chain bucket on the padding row alone (for idle ranks)."""
        for backend in self.backends:
            backend.prepare(batch, padding_row(), PlanKey("decode", self.size))
        if self._dirty_from > 0:
            self.starts[:self._dirty_from].zero_()
            self._dirty_from = 0
        self.graph.replay()

    def close(self) -> None:
        if self.graph is not None:
            self.graph.close()
        self.graph, self._step0_logits, self._batch_generation = None, None, None
        self._dirty_from = self.size

    def padded(self, batch: PersistentBatch, model: Any, stores: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        for store in stores:
            store.clear(store.scratch())
        self.starts.zero_()
        self.out_drafts.zero_()
        for backend in self.backends:
            backend.prepare(batch, padding_row(), PlanKey("decode", self.size))
        with torch.no_grad():
            step0_logits = self._forward_chain(batch, model)
        return step0_logits, self.out_drafts

    def capture(self, batch: PersistentBatch, model: Any, stores: Sequence[Any], recorder: Any) -> None:
        with recorder.warmup():
            exp_logits, _ = self.padded(batch, model, stores)
            expected_logits = exp_logits.clone()
            for store in stores:
                store.clear(store.scratch())
            self.out_drafts.zero_()
        with torch.no_grad(), recorder.capture() as graph:
            self._step0_logits = self._forward_chain(batch, model)
        self.graph = graph
        self._batch_generation = batch.binding.generation
        with recorder.warmup():
            for store in stores:
                store.clear(store.scratch())
            self.out_drafts.zero_()
            graph.replay()
        assert self._step0_logits is not None
        if self.size == 1:
            torch.testing.assert_close(self._step0_logits, expected_logits, rtol=1e-3, atol=1e-3, msg=lambda m: (
                f"a draft chain graph replays other logits than the eager chain it recorded: {m}"))


class DraftExtendGraphPlan:
    """The draft model's extend after a verify step replayed from ``verify`` (doc/specs/mtp.md, SGLang's
    ``EAGLEDraftExtendCudaGraphRunner``): the same D positions a lane, on the target's hidden states
    that graph left in its output. It attends over the same extents as that verify step, so it runs on
    the attention metadata the verify step prepared and prepares nothing: it replays right after its
    verify graph, nothing in between preparing the attention backends (``Plans.draft``). Each lane's
    logits and hidden state at its accepted end; a padded lane's at its first token."""

    def __init__(self, verify: VerifyGraphPlan, backends: Sequence[Backend]) -> None:
        self.verify, self.backends = verify, list(backends)
        size, steps = verify.size, verify.steps
        device = verify.inputs.device
        self.inputs = torch.zeros(size * steps, dtype=torch.int64, device=device)
        self.first = torch.arange(size, device=device) * steps
        self.last_index = self.first.clone()
        self.output: tuple[torch.Tensor, torch.Tensor] | None = None
        self.graph: Any = None
        self._dirty_from = size

    def run(self, view: BatchPlan, input_ids: Tensor, last_index: Tensor) -> tuple[Tensor, Tensor]:
        n, steps = len(view.rows), self.verify.steps
        if view.draft_tokens != steps or not 0 < n <= self.verify.size:
            raise ValueError(f"a draft extend graph runs {steps} tokens a row, at most {self.verify.size} rows")
        return self.run_fast(n, input_ids, last_index)

    def run_fast(self, n: int, input_ids: Tensor, last_index: Tensor) -> tuple[Tensor, Tensor]:
        steps = self.verify.steps
        if not 0 < n <= self.verify.size:
            raise ValueError(f"a draft extend graph runs {steps} tokens a row, at most {self.verify.size} rows")
        tokens = n * steps
        if input_ids.data_ptr() != self.inputs.data_ptr() or not input_ids.is_contiguous():
            self.inputs[:tokens].copy_(input_ids)
        if last_index.data_ptr() != self.last_index.data_ptr() or not last_index.is_contiguous():
            self.last_index[:n].copy_(last_index)
        if n < self._dirty_from:
            self.inputs[tokens:self._dirty_from * steps].zero_()
            self.last_index[n:self._dirty_from].copy_(self.first[n:self._dirty_from])
        self._dirty_from = n
        self.graph.replay()
        assert self.output is not None
        logits, hidden = self.output
        return logits[:n], hidden[:n]

    def run_padding(self) -> None:
        """Replay this draft extend bucket on the padding row alone after ``verify.run_padding``."""
        if self._dirty_from > 0:
            self.inputs[:self._dirty_from * self.verify.steps].zero_()
            self.last_index[:self._dirty_from].copy_(self.first[:self._dirty_from])
            self._dirty_from = 0
        self.graph.replay()

    def close(self) -> None:
        if self.graph is not None:
            self.graph.close()
        self.graph, self.output = None, None
        self._dirty_from = self.verify.size

    def _forward(self, model: Any) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.verify.output is not None, "the verify graph is recorded first"
        return model.draft_forward(self.inputs, self.verify.positions, self.verify.output[1], self.last_index)

    def capture(self, batch: PersistentBatch, model: Any, stores: Sequence[Any], recorder: Any) -> None:
        """After ``verify``'s capture: a warm-up eager forward on the verify bucket's metadata, the capture,
        a replay. Not held to the eager logits, for the reason a verify graph is not."""
        with recorder.warmup():
            for store in stores:
                store.clear(store.scratch())
            for backend in self.backends:
                backend.prepare(batch, verify_padding_row(self.verify.steps), PlanKey("decode", self.verify.size))
            with torch.no_grad():
                self._forward(model)
            for store in stores:
                store.clear(store.scratch())
        with torch.no_grad(), recorder.capture() as graph:
            self.output = self._forward(model)
        self.graph = graph
        with recorder.warmup():
            graph.replay()


def eager_draft_padding_steps(batch: PersistentBatch, model: Any, backends: Sequence[Backend], stores: Sequence[Any],
                              device: torch.device, steps: int, hidden: torch.Tensor) -> None:
    """The draft model's forwards a speculative step runs, eagerly on the padding row: a decode
    forward and the extend of a verify step, so that the kernels they use are seen before any of them
    is recorded (``eager_padding_step``). ``hidden`` ``[1, hidden_size]`` of the draft's dtype."""
    for store in stores:
        store.clear(store.scratch())
    token = torch.zeros(1, dtype=torch.int64, device=device)
    with torch.no_grad():
        for backend in backends:
            backend.prepare(batch, padding_row(), PlanKey("decode", 0))
        model.draft_forward(token, torch.zeros_like(token), hidden, torch.arange(1, device=device))
        for backend in backends:
            backend.prepare(batch, verify_padding_row(steps), PlanKey("decode", 0))
        tokens = torch.zeros(steps, dtype=torch.int64, device=device)
        model.draft_forward(tokens, torch.arange(steps, device=device), hidden.expand(steps, -1).contiguous(),
                            torch.zeros(1, dtype=torch.int64, device=device))
    for store in stores:
        store.clear(store.scratch())

