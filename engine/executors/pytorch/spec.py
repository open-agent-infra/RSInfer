# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""The speculative step of ``executors.pytorch`` (doc/specs/mtp.md): SGLang's ``EAGLEWorkerV2`` for a
chain (srt/speculative/eagle_worker_v2.py, eagle_worker_common.py, spec_utils.py, e838360;
LICENSE.sglang). With graphs, the draft's decode forwards, the verify and the draft extend replay
(``core.plan``); the accept and the commit run eagerly between them.

A decode step of D tokens per row, from the length ``L`` the row is at, its last accepted token ``b``
(``last_token``) and its first draft ``d1`` with the draft model's hidden state there (``spec.drafts``,
``spec.hidden``, left by its last step):

1. ``draft``: the draft model's D - 2 decode forwards, ``d1`` at ``L``, then each argmax at the next;
2. ``verify``: the target over ``[b, d1 .. d_{D-1}]`` at ``L .. L + D - 1``;
3. ``accept`` (``spec.accept@1``), and the GDN states of the accepted step committed (``commit``,
   with the prefix cache's boundary: ``StateTrack`` ``upto = -grid``);
4. ``draft_extend``: the draft model over the same D positions on the target's hidden states and
   predictions, its row at the accepted end giving the next ``d1`` and hidden state.

A prefill step runs the draft model's extend over its chunk after the target's, the inputs shifted by
one (``_draft_extend_for_prefill``): the last one is the next prompt token (``BatchPlan.next_tokens``)
or, ending the prompt, the token just sampled.

Where a row is: a row with ``from_previous`` is where its last step left it (``committed``), which
the scheduler may not know yet; that step's accepted lengths are copied to the host once its verify
finished, and the next step waits for that (``settle``) unless ``spec.async_overlap`` keeps the
committed positions on the device between consecutive CUDA-graph decode steps. A row without drafts
of its own (added again by a full delta) verifies placeholder drafts and accepts one token: a plain
decode step, then its draft extend.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from core.contracts.columns import Column
from core.contracts.plan import DevSpecPlanService
from core.contracts.records import BatchPlan, RowDelta, StateOps
from core.contracts.sampling import SamplingParams
from executors.pytorch.grammar import GrammarConstraints
from executors.pytorch.penalties import OutputPenalties
from unit.runtime.proxy import ServiceProxy, provision_of


def _unwrap(obj: Any) -> Any:
    return provision_of(obj).target() if isinstance(obj, ServiceProxy) else obj

KIND = "gdn.slots"
KV_PAGED_KIND = "kv.paged"


def on_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        return values.to(device)
    return values.pin_memory().to(device, non_blocking=True)


@dataclass
class Accepted:
    """A decode step's accepted lengths on their way to the host."""

    rows: list[int]
    starts: list[int]
    lengths: torch.Tensor
    """``[rows]`` on the host (pinned on CUDA); filled once ``event`` passed."""
    event: Any
    from_prev: list[bool] | None = None
    """When set (async overlapped decode), rows with ``True`` resolve their base start from ``batch.committed`` on settle."""
    superseded: set[int] = field(default_factory=set)


class SpecWorkspace:
    """Scratch for one submit stream. Both host and device use independent ring slots so
    back-to-back ``upload()`` / ``upload_1d()`` calls within a step never alias."""

    SLOTS = 8

    def __init__(self, stream: Any, capacity: int, draft: int, *,
                 device: torch.device | None = None,
                 event_factory: Any = None) -> None:
        self.capacity = capacity
        self.stream = stream
        dev = device if device is not None else stream.device
        use_cuda_api = stream is not None
        self.host = torch.empty((self.SLOTS, 2 * capacity), dtype=torch.int64, pin_memory=use_cuda_api)
        self.host_array = self.host.numpy()
        self.device = torch.empty((self.SLOTS, 2 * capacity), dtype=torch.int64, device=dev)
        self.verify = torch.empty((2, capacity * draft), dtype=torch.int64, device=dev)
        self.drafts_buf = torch.empty((capacity, max(1, draft - 1)), dtype=torch.int64, device=dev)
        # 4-slot device ring for spec_greedy_accept / post-accept outputs
        # so an async linear-state/KDA commit stream never races with the next overlapped step.
        self.accept_out = torch.empty((4, capacity * (draft + 4)), dtype=torch.int64, device=dev)
        mk_ev = event_factory if event_factory is not None else (torch.cuda.Event if use_cuda_api else None)
        self.copied: list[Any] = [mk_ev() for _ in range(self.SLOTS)] if mk_ev is not None else [None] * self.SLOTS
        self.cursor = 0

    def _next_slot(self) -> int:
        slot = self.cursor % self.SLOTS
        event = self.copied[slot]
        if self.cursor >= self.SLOTS and event is not None and not event.query():
            event.synchronize()
        self.cursor += 1
        return slot

    def upload(self, rows: list[int], values: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(rows)
        slot = self._next_slot()
        host = self.host[slot, :2 * n].view(2, n)
        array = self.host_array[slot]
        array[:n] = rows
        array[:n] += 1
        array[n:2 * n] = values
        dev = self.device[slot, :2 * n].view(2, n)
        dev.copy_(host, non_blocking=dev.is_cuda)
        event = self.copied[slot]
        if event is not None:
            event.record(self.stream)
        return dev[0], dev[1]

    def upload_1d(self, values: Sequence[int]) -> torch.Tensor:
        n = len(values)
        slot = self._next_slot()
        host = self.host[slot, :n]
        self.host_array[slot, :n] = values
        dev = self.device[slot, :n]
        dev.copy_(host, non_blocking=dev.is_cuda)
        event = self.copied[slot]
        if event is not None:
            event.record(self.stream)
        return dev


def view(rows: Sequence[int], num_tokens: Sequence[int], positions: Sequence[int], phase: str,
         draft_tokens: int = 0) -> BatchPlan:
    """A step as the backends see one forward of it."""
    return BatchPlan(Column.of("i32", rows), Column.of("i32", num_tokens), Column.of("i32", positions),
                     Column.of("i64", []), Column.of("u8", [0] * len(rows)), phase, 0, draft_tokens)  # type: ignore[arg-type]


def track_steps(starts: torch.Tensor, accept_lens: torch.Tensor, grid: int) -> torch.Tensor:
    """``_verify_commit_step_indices``: the step whose state is at the boundary of ``grid`` the accepted
    tokens cross, or -1."""
    end = starts + accept_lens
    crosses = starts // grid != end // grid
    return torch.where(crosses, (end // grid * grid - starts - 1).clamp_min(0), torch.full_like(starts, -1))


def spec_draft_tokens(config: Any) -> int:
    """``spec.num_draft_tokens`` when speculation is on, else 0; the keys checked as SGLang checks them
    (doc/specs/mtp.md §2.1)."""
    algorithm = config["spec.algorithm"]
    if not algorithm:
        return 0
    if algorithm != "eagle":
        raise ValueError(f"spec.algorithm = {algorithm!r}: only \"\" (off) and \"eagle\" (the MTP layer drafts)")
    steps, topk, tokens = config["spec.num_steps"], config["spec.eagle_topk"], config["spec.num_draft_tokens"]
    if topk != 1:
        raise ValueError(f"spec.eagle_topk = {topk}: only a chain (1) is supported")
    if steps < 1 or tokens != steps + 1:
        raise ValueError(f"spec.num_draft_tokens = {tokens} must be spec.num_steps + 1 = {steps + 1} for a chain")
    return tokens


class Speculative:
    @staticmethod
    def _accepts_kwarg(fn: Any, name: str) -> bool:
        if fn is None:
            return False
        import inspect
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def __init__(self, plans: Any, batch: Any, sampler: Any, draft_tokens: int, hidden_size: int, dtype: str,
                 *, async_overlap: bool = False, catalog: Any = None) -> None:
        self.plans, self.batch, self.sampler, self.catalog = plans, batch, sampler, catalog
        raw_plans = _unwrap(plans)
        self._draft_accepts_sync_bucket = self._accepts_kwarg(getattr(raw_plans, "draft", None), "sync_bucket")
        self._verify_accepts_sync_bucket = self._accepts_kwarg(getattr(raw_plans, "verify", None), "sync_bucket")
        self._commit_accepts_after_event = self._accepts_kwarg(getattr(raw_plans, "commit", None), "after_event")
        self.draft_tokens = draft_tokens
        self.async_overlap = bool(async_overlap)
        batch.prepare_spec(draft_tokens, hidden_size, dtype)
        self._pending: deque[Accepted] = deque()
        self._committed_dev: torch.Tensor | None = None
        self._dev_seeded: set[int] = set()
        self._row_lb: dict[int, int] = {}
        self._row_ub: dict[int, int] = {}
        self._row_has_drafts: set[int] = set()
        self._workspaces: dict[torch.cuda.Stream, SpecWorkspace] = {}
        self._pin_lens: list[torch.Tensor] = []
        self._events: list[Any] = []
        self._accept_events: list[Any] = []
        self._len_slot = 0
        self._arange_cache: dict[tuple[torch.device, int], torch.Tensor] = {}
        self._catalog_ver: int = -1
        self._prep_verify_fn: Any = None
        self._greedy_accept_fn: Any = None
        self._fused_ext: Any = None
        self._post_accept_fallback: Any = False
        self.fast_prefill_pos = False

    def _refresh_fused_ops(self, device: torch.device) -> tuple[Any, Any]:
        if device.type != "cuda" or self.catalog is None:
            return None, None
        ver = int(getattr(self.catalog, "version", 0))
        if ver != self._catalog_ver:
            self._catalog_ver = ver
            self._prep_verify_fn = None
            self._greedy_accept_fn = None
            self._fused_ext = None
            for attr, def_name in (("_prep_verify_fn", "spec.prep_verify@1"), ("_greedy_accept_fn", "spec.greedy_accept@1")):
                try:
                    sel = self.catalog.select(def_name, {})
                    setattr(self, attr, self.catalog.resolve(sel.solution))
                except Exception:  # noqa: BLE001
                    setattr(self, attr, None)
            try:
                sel = self.catalog.select("spec.fused_ext@1", {})
                getter = self.catalog.resolve(sel.solution)
                self._fused_ext = getter() if callable(getter) else getter
            except Exception:  # noqa: BLE001
                self._fused_ext = None
        return self._prep_verify_fn, self._greedy_accept_fn

    def _ext(self, device: torch.device) -> Any:
        self._refresh_fused_ops(device)
        return self._fused_ext

    def _post_accept_fn(self, device: torch.device) -> Any:
        fn = getattr(self.sampler, "post_accept", None)
        if fn is not None:
            return fn
        if device.type != "cuda":
            return None
        if self._post_accept_fallback is False:
            try:
                from executors.pytorch import _triton_post_accept

                self._post_accept_fallback = _triton_post_accept.run_post_accept
            except Exception:  # noqa: BLE001
                self._post_accept_fallback = None
        return self._post_accept_fallback

    @property
    def pending(self) -> Accepted | None:
        return self._pending[-1] if self._pending else None

    @pending.setter
    def pending(self, value: Accepted | None) -> None:
        self._pending.clear()
        self._row_lb.clear()
        self._row_ub.clear()
        self._row_has_drafts.clear()
        if value is not None:
            self._pending.append(value)

    def _ensure_committed_dev(self, device: torch.device) -> torch.Tensor:
        max_rows = int(getattr(self.batch, "max_rows", 0))
        if max_rows <= 0:
            tables = self.batch.binding.buffers()
            max_rows = int(tables["last_token"].shape[0]) - 1
        need = max_rows + 1
        if (self._committed_dev is None or self._committed_dev.device != device
                or self._committed_dev.shape[0] < need):
            self._committed_dev = torch.zeros((need,), dtype=torch.int64, device=device)
            self._dev_seeded.clear()
        return self._committed_dev

    def _seed_committed_dev(self, rows: Sequence[int], idx: torch.Tensor, ends: Sequence[int],
                            device: torch.device) -> None:
        if not rows:
            return
        if device.type != "cuda" and not self.async_overlap:
            return
        buf = self._ensure_committed_dev(device)
        if device.type == "cuda":
            ends_dev = self._workspace(device, len(rows)).upload_1d(ends)
        else:
            ends_dev = torch.tensor(ends, dtype=torch.int64, device=device)
        buf[idx] = ends_dev
        self._dev_seeded.update(rows)

    def _arange(self, device: torch.device, n: int) -> torch.Tensor:
        buf = self._arange_cache.get((device, n))
        if buf is None:
            buf = torch.arange(n, dtype=torch.int64, device=device)
            self._arange_cache[(device, n)] = buf
        return buf

    def _workspace(self, device: torch.device, n: int) -> SpecWorkspace:
        stream = torch.cuda.current_stream(device)
        workspace = self._workspaces.get(stream)
        if workspace is None or workspace.capacity < n:
            workspace = SpecWorkspace(stream, max(n, 64), self.draft_tokens)
            self._workspaces[stream] = workspace
        return workspace

    def _row_metadata(self, rows: list[int], values: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if len(values) != len(rows):
            raise ValueError("expected one metadata value per speculative row")
        if device.type == "cuda":
            return self._workspace(device, len(rows)).upload(rows, values)
        return torch.tensor(rows, dtype=torch.int64, device=device) + 1, torch.tensor(values, dtype=torch.int64, device=device)

    def _upload_values_1d(self, values: Sequence[int], device: torch.device) -> torch.Tensor:
        if device.type == "cuda":
            return self._workspace(device, len(values)).upload_1d(values)
        return torch.tensor(values, dtype=torch.int64, device=device)

    def _argmax(self, logits: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.sampler, "argmax", None)
        return fn(logits) if fn is not None else logits.argmax(dim=-1)

    def _argmax_raw(self, logits: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.sampler, "argmax", None)
        if fn is not None:
            try:
                return fn(logits, dtype=torch.int32)
            except TypeError:
                return fn(logits)
        return logits.argmax(dim=-1)

    def _settle_one(self, p: Accepted, *, sync: bool = True) -> None:
        if sync and p.event is not None:
            p.event.synchronize()
        rows: list[int] = []
        ends: list[int] = []
        from_prev = p.from_prev
        for i, (r, start, length) in enumerate(zip(p.rows, p.starts, p.lengths.tolist(), strict=True)):
            if r not in p.superseded and r in self.batch.rows:
                if from_prev is not None and from_prev[i]:
                    cur = self.batch.committed(r)
                    base = cur if cur is not None else start
                else:
                    base = start
                rows.append(r)
                ends.append(base + int(length))
        if rows:
            self.batch.speculated(rows, ends)

    def settle_ready(self) -> None:
        """Non-blocking drain of completed speculative steps whose accept D2H events have already passed."""
        while self._pending:
            head = self._pending[0]
            if head.event is not None and not head.event.query():
                break
            self._settle_one(self._pending.popleft(), sync=False)
        if not self._pending:
            self._row_lb.clear()
            self._row_ub.clear()
            self._row_has_drafts.clear()

    def can_async_decode(
        self,
        delta: RowDelta,
        plan: BatchPlan,
        device: torch.device | None,
        state: StateOps | None = None,
    ) -> bool:
        """Whether ``plan`` can submit without blocking on ``settle()`` using device-resident starts."""
        if not self.async_overlap or not self._pending or device is None:
            return False
        self.settle_ready()
        if not self._pending or len(self._pending) >= 3:
            # Cap unsettled queue at 3 so 4-slot device/host rings (_pin_lens / accept_out / _events) never wrap.
            return False
        if plan.phase != "decode" or plan.draft_tokens != self.draft_tokens:
            return False
        if delta.full or getattr(self.batch, "rebuilt", False):
            return False
        if getattr(self.sampler, "force_topk", 0) or getattr(self.sampler, "argmax", None) is None:
            return False
        n = len(plan.rows)
        if n == 0:
            return False
        if not isinstance(_unwrap(self.plans), DevSpecPlanService):
            return False
        if not self.plans.supports_dev_spec(n, self.draft_tokens, sync_bucket=plan.bucket):
            return False
        if self._committed_dev is None or self._committed_dev.device != device:
            return False
        removed = {int(r) for r in delta.removed.values()} if len(delta.removed) else set()
        added = {a.row for a in delta.added} if delta.added else set()
        batch_rows: Any = getattr(self.batch, "rows", None)
        if batch_rows is None:
            return False
        max_ctx = int(getattr(self.batch, "max_context_len", 0))
        if max_ctx <= 0:
            return False
        kv_page_size = int(getattr(self.batch, "page_size", 0))
        added_kv_pages: dict[int, int] = {}
        if kv_page_size > 0 and state is not None:
            for assign in state.assign:
                if assign.kind != KV_PAGED_KIND:
                    continue
                offsets = [int(x) for x in assign.offsets.values()]
                for i, r_assign in enumerate(int(x) for x in assign.rows.values()):
                    cnt = offsets[i + 1] - offsets[i]
                    if cnt > 0:
                        added_kv_pages[r_assign] = added_kv_pages.get(r_assign, 0) + cnt
        has_kv_paged = kv_page_size > 0 and (
            bool(added_kv_pages) or any(KV_PAGED_KIND in br.ids for br in batch_rows.values())
        )
        for r_raw, p_raw, prev_raw in zip(plan.rows.values(), plan.positions.values(),
                                          plan.from_previous.values(), strict=True):
            r = int(r_raw)
            p = int(p_raw)
            prev = bool(prev_raw)
            if r in removed or r in added:
                return False
            row = batch_rows.get(r)
            if row is None or row.sampling.grammar is not None:
                return False  # Grammar rows still update their matcher one token at a time.
            if not (row.has_drafts or r in self._row_has_drafts):
                return False
            if prev:
                if not row.has_previous or r not in self._dev_seeded:
                    return False
                if r in self._row_ub:
                    at_ub = self._row_ub[r]
                elif row.committed is not None:
                    at_ub = int(row.committed)
                else:
                    return False
            else:
                at_ub = p
            if at_ub + self.draft_tokens > max_ctx:
                return False
            if has_kv_paged:
                mounted_pages = len(row.ids.get(KV_PAGED_KIND, ())) + added_kv_pages.get(r, 0)
                if at_ub + self.draft_tokens > mounted_pages * kv_page_size:
                    return False
        return True

    def supersede(self, delta: RowDelta, plan: BatchPlan, *, is_async_decode: bool = False) -> None:
        """A validated delta drops old row identities; a prefill publishes fresh starts."""
        if delta.full:
            self._pending.clear()
            self._dev_seeded.clear()
            self._row_lb.clear()
            self._row_ub.clear()
            self._row_has_drafts.clear()
            return
        dropped = {int(r) for r in delta.removed.values()}
        dropped.update(a.row for a in delta.added)
        if dropped:
            self._dev_seeded.difference_update(dropped)
            for r in dropped:
                self._row_lb.pop(r, None)
                self._row_ub.pop(r, None)
                self._row_has_drafts.discard(r)
        if not self._pending:
            return
        if is_async_decode:
            replaced = set(dropped)
            for r_raw, f_raw in zip(plan.rows.values(), plan.from_previous.values(), strict=True):
                if not f_raw:
                    replaced.add(int(r_raw))
        else:
            replaced = set(dropped)
            replaced.update(int(r) for r in plan.rows.values())
        if not replaced:
            return
        kept: deque[Accepted] = deque()
        for p in self._pending:
            p.superseded.update(replaced.intersection(p.rows))
            if len(p.superseded) < len(p.rows):
                kept.append(p)
        self._pending = kept
        if not self._pending:
            self._row_lb.clear()
            self._row_ub.clear()
            self._row_has_drafts.clear()

    def settle(self) -> None:
        """Every pending decode step's rows are where its accepted lengths left them (FIFO)."""
        while self._pending:
            self._settle_one(self._pending.popleft(), sync=True)
        self._row_lb.clear()
        self._row_ub.clear()
        self._row_has_drafts.clear()

    def prefill(self, plan: BatchPlan, rows: list[int], num_tokens: list[int], positions: list[int],
                input_ids: torch.Tensor, pos: torch.Tensor, last_index: torch.Tensor,
                *, sample_at: list[int] | None = None,
                row_ends: torch.Tensor | None = None,
                sample_pos: torch.Tensor | None = None,
                grammar: GrammarConstraints | None = None,
                penalties: OutputPenalties | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The target's prefill and the draft model's extend; the sampled token of each row, and the logits.

        When ``sample_at`` is provided (known continuation chunks where ``plan.next_tokens[i] >= 0``),
        only the rows in ``sample_at`` run target ``lm_head`` and sampling; continuation rows still
        populate the draft model's shifted KV cache via ``row_ends``.
        """
        logits, hidden = self.plans.prefill_hidden(self.batch, plan, input_ids, pos, last_index)
        device = input_ids.device
        nexts = [int(x) for x in plan.next_tokens.values()]
        if sample_at is None:
            strict = grammar.indices(rows) if grammar is not None else []
            if grammar is not None and strict:
                if nexts:
                    strict = [i for i in strict if nexts[i] < 0]
                grammar.mask(logits, rows, strict)
            sampled = self._sample(rows, logits, self.batch.sampling(rows),
                                   [p + n - 1 for p, n in zip(positions, num_tokens, strict=True)], penalties)
            if grammar is not None and strict:
                grammar.accept(rows, strict, sampled)
            if penalties is not None:
                penalties.record(rows, sampled, nexts)
            idx, next_tokens = self._row_metadata(rows, nexts, sampled.device)
            tails = torch.where(next_tokens >= 0, next_tokens, sampled)
            shifted = torch.roll(input_ids, -1)  # each row's inputs one on; the last of each row is its tail
            shifted[last_index] = tails
            draft_logits, draft_hidden = self.plans.draft(self.batch, plan, shifted, pos, hidden, last_index)
            self._keep_idx(idx, self._argmax(draft_logits), draft_hidden)
            record_dev = getattr(self.batch, "record_dev", None) if self.fast_prefill_pos else None
            if record_dev is not None:
                record_dev(rows, idx, sampled)
            else:
                self.batch.record(rows, sampled)
            ends = [p + n for p, n in zip(positions, num_tokens, strict=True)]
            self.batch.speculated(rows, ends)
            self._seed_committed_dev(rows, idx, ends, device)
            return sampled, logits

        ends_idx = last_index if row_ends is None else row_ends
        sample_rows = [rows[i] for i in sample_at]
        if sample_rows:
            strict = grammar.indices(sample_rows) if grammar is not None else []
            if grammar is not None and strict:
                grammar.mask(logits, sample_rows, strict)
            sampled = self._sample(sample_rows, logits, self.batch.sampling(sample_rows),
                                   [positions[i] + num_tokens[i] - 1 for i in sample_at], penalties)
            if grammar is not None and strict:
                grammar.accept(sample_rows, strict, sampled)
            if penalties is not None:
                penalties.record(sample_rows, sampled)
        else:
            sampled = torch.empty(0, dtype=torch.int64, device=device)
        idx, next_tokens = self._row_metadata(rows, nexts, device)
        shifted = torch.roll(input_ids, -1)
        if not sample_rows:
            shifted[ends_idx] = next_tokens
            self.plans.draft(self.batch, plan, shifted, pos, hidden, last_index)
            return sampled, logits
        pos_idx = (sample_pos if sample_pos is not None
                   else on_device(torch.tensor(sample_at, dtype=torch.int64), device))
        tails = next_tokens.clone()
        tails[pos_idx] = sampled
        shifted[ends_idx] = tails
        # Pass full ``ends_idx`` to draft_forward on mixed ending+continuation batches so
        # attention backends with per-row draft caches see every row in the batch.
        draft_logits, draft_hidden = self.plans.draft(self.batch, plan, shifted, pos, hidden, ends_idx)
        sel_idx = idx[pos_idx]
        self._keep_idx(sel_idx, self._argmax(draft_logits[pos_idx]), draft_hidden[pos_idx])
        record_dev = getattr(self.batch, "record_dev", None) if self.fast_prefill_pos else None
        if record_dev is not None:
            record_dev(sample_rows, sel_idx, sampled)
        else:
            self.batch.record(sample_rows, sampled)
        sample_ends = [positions[i] + num_tokens[i] for i in sample_at]
        self.batch.speculated(sample_rows, sample_ends)
        self._seed_committed_dev(sample_rows, sel_idx, sample_ends, device)
        return sampled, logits

    def _sample(self, rows: list[int], logits: torch.Tensor, params: Sequence[SamplingParams],
                positions: list[int], penalties: OutputPenalties | None) -> torch.Tensor:
        if penalties is None:
            return self.sampler.sample(logits, params, positions).to(torch.int64)
        return penalties.sample(self.sampler, logits, rows, params, positions).to(torch.int64)

    def decode(self, plan: BatchPlan, rows: list[int], positions: list[int], bonus: torch.Tensor,
               state_track: tuple[list[int], list[int], list[int]], *,
               rows_dev: torch.Tensor | None = None,
               async_step: bool = False,
               grammar: GrammarConstraints | None = None,
               penalties: OutputPenalties | None = None) -> tuple[torch.Tensor, torch.Tensor, Accepted]:
        """One verify step; the tokens ``[rows, D]`` and accepted lengths ``[rows]`` on the device."""
        d, bs, batch = self.draft_tokens, len(rows), self.batch
        prev = [int(x) for x in plan.from_previous.values()]
        strict = grammar.indices(rows) if grammar is not None else []
        params = batch.sampling(rows)
        device = bonus.device
        tables = batch.binding.buffers()
        if async_step:
            assert self._committed_dev is not None and not strict
            own = [True] * bs
            idx = rows_dev if rows_dev is not None else self._upload_values_1d([r + 1 for r in rows], device)
            if all(prev):
                start = self._committed_dev[idx]
            else:
                pos_dev = self._upload_values_1d(positions, device)
                prev_mask = on_device(torch.tensor(prev, dtype=torch.bool), device)
                start = torch.where(prev_mask, self._committed_dev[idx], pos_dev)
            start_lb: list[int] = []
            start_ub: list[int] = []
            for r, p, f in zip(rows, positions, prev, strict=True):
                if f:
                    c = batch.committed(r)
                    start_lb.append(self._row_lb[r] if r in self._row_lb else (c if c is not None else p))
                    start_ub.append(self._row_ub[r] if r in self._row_ub else (c if c is not None else p))
                else:
                    start_lb.append(p)
                    start_ub.append(p)
            starts = positions
        else:
            starts = [c if f and (c := batch.committed(r)) is not None else p
                      for r, p, f in zip(rows, positions, prev, strict=True)]
            start_lb = starts
            start_ub = starts
            # Drafts are the row's own once it ran since it was added (a full delta adds every row again),
            # whether the scheduler names its token (from_previous, a step in flight) or gives it.
            own = [batch.has_drafts(r) for r in rows]
            for i in strict:
                own[i] = False  # Drafts do not carry matcher state, so commit one constrained token.
            if rows_dev is not None:
                idx = rows_dev
                start = self._upload_values_1d(starts, device)
            else:
                idx, start = self._row_metadata(rows, starts, device)
        lanes = self._arange(device, bs)
        prep_verify_fn, greedy_accept_fn = self._refresh_fused_ops(device)
        ext = self._fused_ext
        last_draft: torch.Tensor | None = None
        plans: Any = self.plans
        dev_plans: DevSpecPlanService | None = plans if isinstance(_unwrap(plans), DevSpecPlanService) else None
        drafts = (dev_plans.draft_chain_dev(batch, bs, idx, start, sync_bucket=plan.bucket)
                  if (d > 2 and dev_plans is not None) else None)
        if drafts is None and d > 2 and ext is not None and bs > 0:
            draft_steps_fn = getattr(self.plans, "draft_steps_dev", None)
            if draft_steps_fn is not None:
                ws = self._workspace(device, bs)
                drafts_cand = ws.drafts_buf[:bs]
                last_draft = draft_steps_fn(
                    batch, bs, d, idx, start, drafts_cand, self._argmax_raw, ext, sync_bucket=plan.bucket
                )
                if last_draft is not None:
                    drafts = drafts_cand
        if drafts is None:
            drafts = tables["spec.drafts"][idx]
            hidden = tables["spec.hidden"][idx]
            token = drafts[:, 0]
            for i in range(d - 2):  # draft_forward: topk 1, each argmax the next one's input
                pos_i = start + i
                out_draft = (dev_plans.draft_decode_dev(batch, bs, idx, token, pos_i, hidden, sync_bucket=plan.bucket)
                             if dev_plans is not None else None)
                if out_draft is None:
                    if async_step:
                        raise RuntimeError("async speculative decode requires device-resident draft graph support")
                    draft_view = view(rows, [1] * bs, [s + i for s in starts], "decode")
                    if plan.bucket != 0:
                        if not self._draft_accepts_sync_bucket:
                            raise RuntimeError(f"plan@1 draft does not support sync_bucket={plan.bucket}")
                        out_draft = self.plans.draft(batch, draft_view, token, pos_i, hidden, lanes,
                                                     sync_bucket=plan.bucket)
                    else:
                        out_draft = self.plans.draft(batch, draft_view, token, pos_i, hidden, lanes)
                logits, hidden = out_draft
                token = self._argmax(logits)
                drafts[:, i + 1] = token
        if prep_verify_fn is not None and bs > 0 and bonus.dtype == torch.int64 and drafts.dtype == torch.int64:
            prep_buf = self._workspace(device, bs).verify
            input_ids, positions_all = prep_buf[0, :bs * d], prep_buf[1, :bs * d]
            if last_draft is not None:
                prep_verify_fn(bonus.contiguous(), drafts, start, input_ids, positions_all, d, last_draft)
            else:
                prep_verify_fn(bonus.contiguous(), drafts, start, input_ids, positions_all, d)
        else:
            if last_draft is not None:
                drafts[:, d - 2] = last_draft.to(torch.int64)
            steps = self._arange(device, d)
            positions_all = (start[:, None] + steps).flatten()
            input_ids = torch.cat([bonus.view(-1, 1), drafts], dim=1).flatten()
        out_verify = (dev_plans.verify_dev(batch, rows, idx, start, start_lb, input_ids, positions_all,
                                           sync_bucket=plan.bucket)
                      if dev_plans is not None else None)
        if out_verify is None:
            if async_step:
                raise RuntimeError("async speculative decode requires device-resident verify graph support")
            verify_view = view(rows, [d] * bs, starts, "decode", d)
            if plan.bucket != 0:
                if not self._verify_accepts_sync_bucket:
                    raise RuntimeError(f"plan@1 verify does not support sync_bucket={plan.bucket}")
                out_verify = self.plans.verify(batch, verify_view, input_ids, positions_all, sync_bucket=plan.bucket)
            else:
                out_verify = self.plans.verify(batch, verify_view, input_ids, positions_all)
        logits, target_hidden = out_verify
        logits = logits.view(bs, d, -1)
        _, _, uptos = state_track
        grids = {-u for u in uptos if u < 0}
        if len(grids) > 1:
            raise ValueError(f"a speculative step's rows track at different grids {sorted(grids)}")
        track_grid = grids.pop() if grids else 0
        slot = self._len_slot & 3
        fast_greedy = (
            greedy_accept_fn is not None and bs > 0 and all(own)
            and not getattr(self.sampler, "force_topk", 0)
            and getattr(self.sampler, "argmax", None) is not None
            and drafts.dtype == torch.int64
            and all(0 <= p.temperature < 1e-6 or p.top_k == 1 for p in params)
        )
        penalized = [i for i, p in enumerate(params) if own[i] and p.has_output_penalties]
        verified: tuple[torch.Tensor, torch.Tensor] | None = None
        if penalized:
            assert penalties is not None
            penalty_idx = self._upload_values_1d(penalized, device)
            penalty_pred = penalties.predict_drafts(
                self.sampler, logits, drafts, [rows[i] for i in penalized],
                [params[i] for i in penalized], start, penalty_idx,
            )
            verified = penalty_idx, penalty_pred
        updated_committed = False
        if fast_greedy:
            assert greedy_accept_fn is not None
            if verified is not None and len(penalized) == bs:
                pred = verified[1].flatten().to(torch.int32)
            else:
                pred = self.sampler.argmax(logits.reshape(bs * d, -1), dtype=torch.int32)
                if verified is not None:
                    penalty_idx, penalty_pred = verified
                    pred.view(bs, d).index_copy_(0, penalty_idx, penalty_pred.to(pred.dtype))
            out_buf = self._workspace(device, bs).accept_out[slot, :bs * (d + 4)]
            tokens_flat = out_buf[:bs * d]
            tokens = tokens_flat.view(bs, d)
            accept = out_buf[bs * d : bs * d + bs]
            commit_steps = out_buf[bs * d + bs : bs * d + 2 * bs]
            kept = out_buf[bs * d + 2 * bs : bs * d + 3 * bs]
            extend_last_idx = out_buf[bs * d + 3 * bs : bs * d + 4 * bs]
            last_tok_table = tables.get("last_token")
            can_inline_record = (
                last_tok_table is not None and last_tok_table.dtype == torch.int64
                and hasattr(batch, "rows") and hasattr(batch, "record_dev")
            )
            greedy_accept_fn(
                pred, drafts, start,
                idx if can_inline_record else None,
                last_tok_table if can_inline_record else None,
                tokens_flat, accept, commit_steps, kept, extend_last_idx,
                d, track_grid,
            )
            if can_inline_record:
                for r in rows:
                    batch.rows[r].has_previous = True
            else:
                last_tok = tokens.gather(1, commit_steps.view(-1, 1)).view(-1)
                record_dev = getattr(batch, "record_dev", None)
                if record_dev is not None:
                    record_dev(rows, idx, last_tok)
                else:
                    batch.record(rows, last_tok)
        else:
            if verified is not None:
                penalty_idx, penalty_pred = verified
                # For a seeded penalty row, verify against the same per-position draws as ordinary
                # decode. Stop at the first mismatch and use that draw as the correction token.
                matches = drafts.index_select(0, penalty_idx) == penalty_pred[:, :-1]
                penalty_accept = 1 + matches.to(torch.int64).cumprod(dim=1).sum(dim=1)
                tokens = penalty_pred.to(torch.int64)
                accept = penalty_accept
                if len(penalized) < bs:
                    checked = set(penalized)
                    ordinary = [i for i in range(bs) if i not in checked]
                    ordinary_idx = self._upload_values_1d(ordinary, device)
                    ordinary_tokens, ordinary_accept = self.sampler.accept(
                        logits.index_select(0, ordinary_idx), drafts.index_select(0, ordinary_idx),
                        [params[i] for i in ordinary], start.index_select(0, ordinary_idx),
                    )
                    tokens = tokens.new_empty((bs, d)).index_copy_(0, penalty_idx, tokens)
                    tokens.index_copy_(0, ordinary_idx, ordinary_tokens.to(tokens.dtype))
                    accept = accept.new_empty(bs).index_copy_(0, penalty_idx, accept)
                    accept.index_copy_(0, ordinary_idx, ordinary_accept.to(accept.dtype))
            else:
                tokens, accept = self.sampler.accept(logits, drafts, params, start)
            if not all(own):  # placeholder drafts: one token, drawn as a plain decode step draws it
                plain_idx = [i for i, has_own in enumerate(own) if not has_own]
                plain_rows = [rows[i] for i in plain_idx]
                plain_logits = logits[plain_idx, 0]
                strict_set = set(strict)
                plain_strict = [pos for pos, i in enumerate(plain_idx) if i in strict_set]
                if grammar is not None and plain_strict:
                    grammar.mask(plain_logits, plain_rows, plain_strict)
                plain = self._sample(plain_rows, plain_logits, [params[i] for i in plain_idx],
                                     [starts[i] for i in plain_idx], penalties).to(tokens.dtype)
                if grammar is not None and plain_strict:
                    grammar.accept(plain_rows, plain_strict, plain)
                idx_dev = on_device(torch.tensor(plain_idx, dtype=torch.int64), device)
                tokens[idx_dev, 0] = plain
                accept[idx_dev] = 1
                if penalties is not None:
                    penalties.record(plain_rows, plain)
            last_tok_table = tables.get("last_token")
            post_accept_fn = self._post_accept_fn(device)
            can_fused_post = (
                post_accept_fn is not None
                and bs > 0 and all(own)
                and last_tok_table is not None and last_tok_table.dtype == torch.int64
                and hasattr(batch, "rows") and hasattr(batch, "record_dev")
                and tokens.dtype == torch.int64 and accept.dtype == torch.int64
            )
            if can_fused_post:
                assert post_accept_fn is not None and last_tok_table is not None
                if device.type == "cuda":
                    out_buf = self._workspace(device, bs).accept_out[slot, :3 * bs]
                else:
                    out_buf = torch.empty((3 * bs,), dtype=torch.int64, device=device)
                commit_steps = out_buf[:bs]
                kept = out_buf[bs:2 * bs]
                extend_last_idx = out_buf[2 * bs:3 * bs]
                post_accept_fn(
                    tokens, accept, start, idx, last_tok_table, self._ensure_committed_dev(device),
                    commit_steps, kept, extend_last_idx, d, track_grid,
                )
                for r in rows:
                    batch.rows[r].has_previous = True
                self._dev_seeded.update(rows)
                updated_committed = True
            else:
                accept = accept.to(torch.int64)
                commit_steps = accept - 1
                kept = track_steps(start, accept, track_grid) if track_grid else torch.full_like(start, -1)
                last_tok = tokens.gather(1, commit_steps.view(-1, 1)).view(-1)
                record_dev = getattr(batch, "record_dev", None)
                if record_dev is not None:
                    record_dev(rows, idx, last_tok)
                else:
                    batch.record(rows, last_tok)
                extend_last_idx = lanes * d + commit_steps
        if verified is not None:
            assert penalties is not None
            penalty_idx, _ = verified
            penalties.record_verified([rows[i] for i in penalized], tokens.index_select(0, penalty_idx),
                                      accept.index_select(0, penalty_idx))
        if not updated_committed and (device.type == "cuda" or self.async_overlap):
            self._ensure_committed_dev(device)[idx] = start + accept
            self._dev_seeded.update(rows)
        # Publish the accepted lengths before commit & draft extend, so the CPU scheduler unblocks
        # immediately without waiting behind state commits or draft extend.
        lengths = accept
        event = None
        after_accept = None
        if device.type == "cuda":
            cap = max(bs, 64)
            if not self._pin_lens or self._pin_lens[0].shape[0] < cap:
                self._pin_lens = [torch.empty((cap,), dtype=torch.int64, pin_memory=True) for _ in range(4)]
                self._events = [torch.cuda.Event() for _ in range(4)]
                self._accept_events = [torch.cuda.Event() for _ in range(4)]
            self._len_slot += 1
            lengths = self._pin_lens[slot][:bs]
            lengths.copy_(accept, non_blocking=True)
            event = self._events[slot]
            event.record()
            after_accept = self._accept_events[slot]
            after_accept.record()
        # When draft_extend replays a captured graph it leaves verify's attention layout untouched,
        # so queue draft_extend on main stream first and launch commit right after waiting on
        # after_accept (allowing backends with an auxiliary commit stream to overlap both).
        graph_extend = device.type == "cuda" and getattr(self.plans, "replayed", None) is not None
        if not graph_extend:
            self.plans.commit(commit_steps, kept)
        out_ext = (dev_plans.draft_extend_fast(bs, tokens.flatten(), extend_last_idx)
                   if dev_plans is not None and getattr(self.plans, "replayed", None) is not None else None)
        if out_ext is None:
            out_ext = self.plans.draft(batch, view(rows, [d] * bs, starts, "decode", d), tokens.flatten(),
                                       positions_all, target_hidden, extend_last_idx)
        draft_logits, draft_hidden = out_ext
        self._keep_idx(idx, self._argmax(draft_logits), draft_hidden)
        if graph_extend:
            if after_accept is not None and self._commit_accepts_after_event:
                self.plans.commit(commit_steps, kept, after_event=after_accept)
            else:
                self.plans.commit(commit_steps, kept)
        for r, lb, ub in zip(rows, start_lb, start_ub, strict=True):
            self._row_lb[r] = lb + 1
            self._row_ub[r] = ub + d
            self._row_has_drafts.add(r)
        done = Accepted(rows, starts, lengths, event, from_prev=[bool(f) for f in prev] if async_step else None)
        self._pending.append(done)
        return tokens, accept, done

    def _keep_idx(self, idx: torch.Tensor, first: torch.Tensor, hidden: torch.Tensor) -> None:
        tables = self.batch.binding.buffers()
        tables["spec.drafts"][idx, 0] = first.to(torch.int64)
        tables["spec.hidden"][idx] = hidden.to(tables["spec.hidden"].dtype)

    def _keep(self, rows: list[int], first: torch.Tensor, hidden: torch.Tensor) -> None:
        idx = on_device(torch.tensor(rows, dtype=torch.int64) + 1, first.device)
        self._keep_idx(idx, first, hidden)
