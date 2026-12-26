# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""The speculative step of ``executors.pytorch`` (doc/specs/mtp.md): SGLang's ``EAGLEWorkerV2`` for a
chain (srt/speculative/eagle_worker_v2.py, eagle_worker_common.py, spec_utils.py, e838360;
LICENSE.sglang), plus model-agnostic ``BlockDrafter`` delegation and 2-step async speculative
overlap (``spec.async_overlap``).

With graphs, the draft's decode forwards (or fused ``DraftChainGraphPlan``), the verify and the
draft extend replay (``core.plan``); the accept and the commit run between them. A model exposing
``model.block_drafter`` (implementing ``core.contracts.plan.BlockDrafter``) emits all ``D - 1``
draft tokens per row in a single call while reusing this module's verify, sampling, 2-step async
overlap, and post-accept pipeline.

With ``spec.async_overlap = true``, consecutive CUDA-graph speculative decode steps track each
row's committed position on the device (``_committed_dev``) and launch without host ``settle()``
synchronization while up to 3 steps are in flight (bounded by ``max_context_len`` and mounted
paged state capacity).
"""

from __future__ import annotations

import inspect
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from core.contracts.columns import Column
from core.contracts.plan import AsyncSpecBatch, BlockDrafter, DevSpecPlanService, SpecPlugin
from core.contracts.records import BatchPlan, RowDelta, StateOps
from unit.runtime.proxy import ServiceProxy, provision_of


def _unwrap(obj: Any) -> Any:
    return provision_of(obj).target() if isinstance(obj, ServiceProxy) else obj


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
    """For async-overlapped steps, whether each row continued from the prior in-flight step."""
    superseded: set[int] = field(default_factory=set)
    """Rows whose state was overwritten or dropped before this step settled."""


class SpecWorkspace:
    """Scratch ring for one submit stream: 8 event-guarded H2D slots plus 4 post-accept device slots."""

    SLOTS = 8

    def __init__(self, stream: Any, capacity: int, *, device: torch.device | None = None) -> None:
        self.capacity = capacity
        self.stream = stream
        dev = device if device is not None else stream.device
        use_cuda = stream is not None
        self.host = torch.empty((self.SLOTS, 2 * capacity), dtype=torch.int64, pin_memory=use_cuda)
        self.host_array = self.host.numpy()
        self.device = torch.empty((self.SLOTS, 2 * capacity), dtype=torch.int64, device=dev)
        self.accept_out = torch.empty((4, 3 * capacity), dtype=torch.int64, device=dev)
        self.copied: list[Any] = [torch.cuda.Event() for _ in range(self.SLOTS)] if use_cuda else [None] * self.SLOTS
        self.cursor = 0

    def _next_slot(self) -> int:
        slot = self.cursor % self.SLOTS
        ev = self.copied[slot]
        if self.cursor >= self.SLOTS and ev is not None and not ev.query():
            ev.synchronize()
        self.cursor += 1
        return slot

    def upload(self, rows: Sequence[int], values: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(rows)
        slot = self._next_slot()
        arr = self.host_array[slot]
        arr[:n] = rows
        arr[:n] += 1
        arr[n:2 * n] = values
        host = self.host[slot, :2 * n].view(2, n)
        dev = self.device[slot, :2 * n].view(2, n)
        dev.copy_(host, non_blocking=dev.is_cuda)
        ev = self.copied[slot]
        if ev is not None:
            ev.record(self.stream)
        return dev[0], dev[1]

    def upload_1d(self, values: Sequence[int]) -> torch.Tensor:
        n = len(values)
        slot = self._next_slot()
        self.host_array[slot, :n] = values
        host = self.host[slot, :n]
        dev = self.device[slot, :n]
        dev.copy_(host, non_blocking=dev.is_cuda)
        ev = self.copied[slot]
        if ev is not None:
            ev.record(self.stream)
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


def spec_draft_tokens(config: Any, model: Any = None) -> int:
    """``spec.num_draft_tokens`` when speculation is on, else 0.

    Delegates config validation to ``model.spec_plugin`` (``SpecPlugin``) or
    ``model.block_drafter`` (``BlockDrafter``) when present; otherwise validates the built-in
    chain algorithm (``"eagle"``).
    """
    if model is not None:
        raw_plugin = getattr(model, "spec_plugin", None)
        raw_drafter = getattr(model, "block_drafter", None)
        if raw_plugin is not None and raw_drafter is not None:
            raise ValueError("a model cannot expose both spec_plugin and block_drafter simultaneously")
        if raw_plugin is not None:
            target = _unwrap(raw_plugin)
            if not isinstance(target, SpecPlugin):
                raise TypeError(
                    f"model.spec_plugin ({type(target).__name__}) must implement core.contracts.plan.SpecPlugin"
                )
            return int(cast(SpecPlugin, raw_plugin).validate_spec_config(config))
        if raw_drafter is not None:
            target = _unwrap(raw_drafter)
            if not isinstance(target, BlockDrafter):
                raise TypeError(
                    f"model.block_drafter ({type(target).__name__}) must implement core.contracts.plan.BlockDrafter"
                )
            return int(cast(BlockDrafter, raw_drafter).validate_spec_config(config))
    algorithm = config["spec.algorithm"]
    if not algorithm:
        return 0
    if algorithm != "eagle":
        raise ValueError(
            f"spec.algorithm = {algorithm!r}: only \"\" (off) and \"eagle\" (built-in chain); "
            "custom algorithms require model.block_drafter or model.spec_plugin"
        )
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
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def __init__(self, plans: Any, batch: Any, sampler: Any, draft_tokens: int, hidden_size: int, dtype: str,
                 *, async_overlap: bool = True, drafter: BlockDrafter | None = None) -> None:
        self.plans, self.batch, self.sampler = plans, batch, sampler
        self.drafter = drafter
        raw_plans = _unwrap(plans)
        self._draft_accepts_sync_bucket = self._accepts_kwarg(getattr(raw_plans, "draft", None), "sync_bucket")
        self._verify_accepts_sync_bucket = self._accepts_kwarg(getattr(raw_plans, "verify", None), "sync_bucket")
        self._verify_accepts_greedy = self._accepts_kwarg(getattr(raw_plans, "verify", None), "greedy")
        self._verify_dev_accepts_greedy = self._accepts_kwarg(getattr(raw_plans, "verify_dev", None), "greedy")
        self._commit_accepts_after_event = self._accepts_kwarg(getattr(raw_plans, "commit", None), "after_event")
        self.draft_tokens = draft_tokens
        self.async_overlap = bool(async_overlap)
        batch.prepare_spec(draft_tokens, hidden_size, dtype)
        self._pending: deque[Accepted] = deque()
        self._committed_dev: torch.Tensor | None = None
        """Device-resident committed sequence length per batch row (``[max_rows + 1]``, int64)."""
        self._dev_seeded: set[int] = set()
        """Rows whose ``_committed_dev`` slot holds an authoritative device-side committed length."""
        self._row_lb: dict[int, int] = {}
        """Conservative lower bound of committed length for rows with pending async steps."""
        self._row_ub: dict[int, int] = {}
        """Conservative upper bound of committed length for rows with pending async steps."""
        self._row_has_drafts: set[int] = set()
        """Rows that produced drafts in a pending async step not yet settled into ``batch``."""
        self._pin_lens: list[torch.Tensor] = []
        self._events: list[Any] = []
        self._accept_events: list[Any] = []
        self._len_slot = 0
        self._workspaces: dict[Any, SpecWorkspace] = {}
        self._arange_cache: dict[tuple[torch.device, int], torch.Tensor] = {}

    @property
    def pending(self) -> Accepted | None:
        return self._pending[-1] if self._pending else None

    @pending.setter
    def pending(self, value: Accepted | None) -> None:
        self._pending.clear()
        if value is not None:
            self._pending.append(value)

    def _arange(self, device: torch.device, n: int) -> torch.Tensor:
        key = (device, n)
        out = self._arange_cache.get(key)
        if out is None:
            out = torch.arange(n, dtype=torch.int64, device=device)
            self._arange_cache[key] = out
        return out

    def _argmax(self, logits: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.sampler, "argmax", None)
        if fn is not None:
            return fn(logits)
        return logits.argmax(dim=-1)

    def _ensure_committed_dev(self, device: torch.device) -> torch.Tensor:
        size = int(self.batch.binding.buffers()["last_token"].shape[0])
        if self._committed_dev is None or self._committed_dev.device != device or self._committed_dev.shape[0] < size:
            self._committed_dev = torch.zeros(size, dtype=torch.int64, device=device)
            self._dev_seeded.clear()
        return self._committed_dev

    def _async_batch(self) -> AsyncSpecBatch | None:
        batch = self.batch
        return cast(AsyncSpecBatch, batch) if isinstance(_unwrap(batch), AsyncSpecBatch) else None

    def _batch_has_row(self, row: int) -> bool:
        ab = self._async_batch()
        if ab is not None:
            return ab.has_row(row)
        rows = getattr(self.batch, "rows", None)
        return row in rows if rows is not None else True

    def _sync_ring_events(self) -> None:
        for ev in self._events:
            if ev is not None and not ev.query():
                ev.synchronize()

    def _workspace(self, device: torch.device, n: int) -> SpecWorkspace:
        stream = torch.cuda.current_stream(device)
        ws = self._workspaces.get(stream)
        ab = self._async_batch()
        cap = max(n, int(ab.max_rows) if ab is not None else 0, 64)
        if ws is None or ws.capacity < n:
            if ws is not None:
                self._sync_ring_events()
            ws = SpecWorkspace(stream, cap, device=device)
            self._workspaces[stream] = ws
        return ws

    def _row_metadata(self, rows: list[int], values: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if device.type != "cuda":
            return (torch.tensor([r + 1 for r in rows], dtype=torch.int64, device=device),
                    torch.tensor(values, dtype=torch.int64, device=device))
        return self._workspace(device, len(rows)).upload(rows, values)

    def _seed_committed_dev(self, rows: list[int], idx: torch.Tensor, ends: list[int], device: torch.device) -> None:
        if not rows or (device.type != "cuda" and not self.async_overlap):
            return
        dev = self._ensure_committed_dev(device)
        if device.type == "cuda":
            dev[idx] = self._workspace(device, len(rows)).upload_1d(ends)
        else:
            dev[idx] = torch.tensor(ends, dtype=torch.int64, device=device)
        self._dev_seeded.update(rows)

    def _settle_one(self, p: Accepted, *, sync: bool) -> None:
        if sync and p.event is not None:
            p.event.synchronize()
        rows: list[int] = []
        ends: list[int] = []
        from_prev = p.from_prev
        for i, (r, start, length) in enumerate(zip(p.rows, p.starts, p.lengths.tolist(), strict=True)):
            if r not in p.superseded and self._batch_has_row(r):
                if from_prev is not None and from_prev[i]:
                    cur = self.batch.committed(r)
                    base = cur if cur is not None else start
                else:
                    base = start
                rows.append(r)
                ends.append(base + int(length))
        if rows:
            self.batch.speculated(rows, ends)

    def _recompute_bounds(self) -> None:
        """Re-anchor conservative committed bounds and pending-draft flags from ``batch`` plus
        the remaining unsettled entries in ``self._pending`` (at most 3 steps)."""
        self._row_lb.clear()
        self._row_ub.clear()
        self._row_has_drafts.clear()
        if not self._pending:
            return
        d = self.draft_tokens
        for p in self._pending:
            from_prev = p.from_prev
            for i, (r, start) in enumerate(zip(p.rows, p.starts, strict=True)):
                if r in p.superseded or not self._batch_has_row(r):
                    continue
                if r in self._row_lb:
                    lb = self._row_lb[r]
                    ub = self._row_ub[r]
                elif from_prev is not None and from_prev[i]:
                    cur = self.batch.committed(r)
                    base = cur if cur is not None else start
                    lb, ub = base, base
                else:
                    lb, ub = start, start
                self._row_lb[r] = lb + 1
                self._row_ub[r] = ub + d
                self._row_has_drafts.add(r)

    def settle_ready(self) -> None:
        """Non-blocking drain of completed speculative steps whose accept D2H events have already passed."""
        popped = False
        while self._pending:
            head = self._pending[0]
            if head.event is not None and not head.event.query():
                break
            self._settle_one(self._pending.popleft(), sync=False)
            popped = True
        if popped:
            self._recompute_bounds()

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
            return False
        # Supersession can leave holes. The first slot to wrap onto a live reader
        # must belong to the FIFO head, even when fewer than three results remain.
        if self._events and self._pending[0].event is self._events[self._len_slot & 3]:
            return False
        if plan.phase != "decode" or plan.draft_tokens != self.draft_tokens:
            return False
        if getattr(self.sampler, "force_topk", 0):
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
        ab = self._async_batch()
        if ab is None:
            return False
        return ab.can_advance_spec(
            delta, plan, state, self.draft_tokens, self._row_ub, self._row_has_drafts, self._dev_seeded
        )

    def supersede(self, delta: RowDelta, plan: BatchPlan, *, is_async_decode: bool = False) -> None:
        """A validated delta drops old row identities; a prefill publishes fresh starts."""
        if delta.full:
            self._pending.clear()
            self._dev_seeded.clear()
            self._row_lb.clear()
            self._row_ub.clear()
            self._row_has_drafts.clear()
            if self.drafter is not None:
                self.drafter.reset_rows(None)
            return
        dropped = {int(r) for r in delta.removed.values()}
        dropped.update(a.row for a in delta.added)
        if dropped:
            self._dev_seeded.difference_update(dropped)
            for r in dropped:
                self._row_lb.pop(r, None)
                self._row_ub.pop(r, None)
                self._row_has_drafts.discard(r)
            if self.drafter is not None:
                self.drafter.reset_rows(dropped)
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
        changed = False
        for p in self._pending:
            hit = replaced.intersection(p.rows)
            if hit:
                p.superseded.update(hit)
                changed = True
            if len(p.superseded) < len(p.rows):
                kept.append(p)
            else:
                changed = True
        self._pending = kept
        if changed:
            self._recompute_bounds()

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
                sample_pos: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The target's prefill and the draft model's extend; the sampled token of each row, and the logits.

        When ``sample_at`` is provided (known continuation chunks where ``plan.next_tokens[i] >= 0``),
        only the rows in ``sample_at`` run target ``lm_head`` and sampling; continuation rows still
        populate the draft model's state via ``row_ends``.
        """
        logits, hidden = self.plans.prefill_hidden(self.batch, plan, input_ids, pos, last_index)
        device = input_ids.device
        nexts = [int(x) for x in plan.next_tokens.values()]
        if sample_at is None:
            sampled = self.sampler.sample(logits, self.batch.sampling(rows),
                                          [p + n - 1 for p, n in zip(positions, num_tokens, strict=True)]).to(torch.int64)
            idx, next_tokens = self._row_metadata(rows, nexts if nexts else [-1] * len(rows), sampled.device)
            if self.drafter is not None:
                new_drafts = self.drafter.prefill_draft(rows, positions, num_tokens, sampled, hidden)
                self.batch.binding.buffers()["spec.drafts"][idx] = new_drafts.to(torch.int64)
            else:
                tails = torch.where(next_tokens >= 0, next_tokens, sampled)
                shifted = torch.roll(input_ids, -1)  # each row's inputs one on; the last of each row is its tail
                shifted[last_index] = tails
                draft_logits, draft_hidden = self.plans.draft(self.batch, plan, shifted, pos, hidden, last_index)
                self._keep_idx(idx, self._argmax(draft_logits), draft_hidden)
            record_dev = getattr(self.batch, "record_dev", None)
            if record_dev is not None:
                record_dev(rows, idx, sampled)
            else:
                self.batch.record(rows, sampled)
            ends = [p + n for p, n in zip(positions, num_tokens, strict=True)]
            self.batch.speculated(rows, ends)
            self._seed_committed_dev(rows, idx, ends, sampled.device)
            return sampled, logits

        ends_idx = row_ends if row_ends is not None else on_device(torch.cumsum(torch.tensor(num_tokens), dim=0) - 1, device)
        sample_rows = [rows[i] for i in sample_at]
        if sample_rows:
            sampled = self.sampler.sample(
                logits, self.batch.sampling(sample_rows),
                [positions[i] + num_tokens[i] - 1 for i in sample_at],
            ).to(torch.int64)
        else:
            sampled = torch.empty(0, dtype=torch.int64, device=device)
        idx, next_tokens = self._row_metadata(rows, nexts if nexts else [-1] * len(rows), device)
        if self.drafter is not None:
            if not sample_rows:
                self.drafter.prefill_draft(rows, positions, num_tokens, sampled, hidden, sample_at=())
                return sampled, logits
            pos_idx = (sample_pos if sample_pos is not None
                       else on_device(torch.tensor(sample_at, dtype=torch.int64), device))
            new_drafts = self.drafter.prefill_draft(
                rows, positions, num_tokens, sampled, hidden, sample_at=sample_at
            )
            sel_idx = idx[pos_idx]
            self.batch.binding.buffers()["spec.drafts"][sel_idx] = new_drafts.to(torch.int64)
            record_dev = getattr(self.batch, "record_dev", None)
            if record_dev is not None:
                record_dev(sample_rows, sel_idx, sampled)
            else:
                self.batch.record(sample_rows, sampled)
            sample_ends = [positions[i] + num_tokens[i] for i in sample_at]
            self.batch.speculated(sample_rows, sample_ends)
            self._seed_committed_dev(sample_rows, sel_idx, sample_ends, device)
            return sampled, logits

        shifted = torch.roll(input_ids, -1)
        if not sample_rows:
            shifted[ends_idx] = next_tokens
            self.plans.draft(self.batch, plan, shifted, pos, hidden, ends_idx[:1])
            return sampled, logits
        pos_idx = (sample_pos if sample_pos is not None
                   else on_device(torch.tensor(sample_at, dtype=torch.int64), device))
        tails = next_tokens.clone()
        tails[pos_idx] = sampled
        shifted[ends_idx] = tails
        draft_logits, draft_hidden = self.plans.draft(self.batch, plan, shifted, pos, hidden, last_index)
        sel_idx = idx[pos_idx]
        self._keep_idx(sel_idx, self._argmax(draft_logits), draft_hidden)
        ab = self._async_batch()
        if ab is not None:
            ab.record_dev(sample_rows, sel_idx, sampled)
        else:
            self.batch.record(sample_rows, sampled)
        sample_ends = [positions[i] + num_tokens[i] for i in sample_at]
        self.batch.speculated(sample_rows, sample_ends)
        self._seed_committed_dev(sample_rows, sel_idx, sample_ends, device)
        return sampled, logits

    def decode(self, plan: BatchPlan, rows: list[int], positions: list[int], bonus: torch.Tensor,
               state_track: tuple[list[int], list[int], list[int]],
               *, rows_dev: torch.Tensor | None = None,
               async_step: bool = False) -> tuple[torch.Tensor, torch.Tensor, Accepted]:
        """One verify step; the tokens ``[rows, D]`` and accepted lengths ``[rows]`` on the device."""
        d, bs, batch = self.draft_tokens, len(rows), self.batch
        prev = [int(x) for x in plan.from_previous.values()]
        starts: list[int] = []
        start_lb: list[int] = []
        start_ub: list[int] = []
        for r, p, f in zip(rows, positions, prev, strict=True):
            if f:
                c = batch.committed(r)
                s = c if c is not None else p
                starts.append(s)
                start_lb.append(self._row_lb[r] if r in self._row_lb else s)
                start_ub.append(self._row_ub[r] if r in self._row_ub else s)
            else:
                starts.append(p)
                start_lb.append(p)
                start_ub.append(p)
        own = [batch.has_drafts(r) or r in self._row_has_drafts for r in rows]
        tables = batch.binding.buffers()
        device = bonus.device
        if async_step:
            idx = rows_dev if rows_dev is not None else on_device(torch.tensor(rows, dtype=torch.int64) + 1, device)
            committed = self._ensure_committed_dev(device)
            if all(prev):
                start = committed[idx]
            else:
                host_starts = on_device(torch.tensor(starts, dtype=torch.int64), device)
                prev_mask = on_device(torch.tensor([bool(f) for f in prev], dtype=torch.bool), device)
                start = torch.where(prev_mask, committed[idx], host_starts)
        else:
            idx, start = self._row_metadata(rows, starts, device)
        lanes = self._arange(device, bs)
        plans: Any = self.plans
        dev_plans: DevSpecPlanService | None = plans if isinstance(_unwrap(plans), DevSpecPlanService) else None
        async_batch = self._async_batch()

        def _fallback_sync() -> None:
            nonlocal async_step, starts, start_lb, start_ub
            if not async_step:
                return
            self.settle()
            starts = [
                (c if (c := batch.committed(r)) is not None else s) if f else s
                for r, s, f in zip(rows, starts, prev, strict=True)
            ]
            start_lb = list(starts)
            start_ub = list(starts)
            async_step = False

        if self.drafter is not None:
            # Block drafter: spec.drafts[idx] already holds all D - 1 draft tokens from previous step.
            drafts = tables["spec.drafts"][idx]
        else:
            drafts_chain = (dev_plans.draft_chain_dev(batch, bs, idx, start, sync_bucket=plan.bucket)
                            if (d > 2 and dev_plans is not None) else None)
            if drafts_chain is not None:
                drafts = drafts_chain
            else:
                drafts = tables["spec.drafts"][idx].clone()
                hidden = tables["spec.hidden"][idx].clone()
                token = drafts[:, 0]
                for i in range(d - 2):  # draft_forward: topk 1, each argmax the next one's input
                    pos_i = start + i
                    out_draft = (dev_plans.draft_decode_dev(batch, bs, idx, token, pos_i, hidden,
                                                            sync_bucket=plan.bucket)
                                 if dev_plans is not None else None)
                    if out_draft is None:
                        _fallback_sync()
                        draft_view = view(rows, [1] * bs, [s + i for s in starts], "decode")
                        if plan.bucket != 0:
                            if not self._draft_accepts_sync_bucket:
                                raise RuntimeError(f"plan@1 draft does not support sync_bucket={plan.bucket}")
                            out_draft = self.plans.draft(batch, draft_view, token, pos_i, hidden, lanes,
                                                         sync_bucket=plan.bucket)
                        else:
                            out_draft = self.plans.draft(batch, draft_view, token, pos_i, hidden, lanes)
                    logits_d, hidden = out_draft
                    token = self._argmax(logits_d)
                    drafts[:, i + 1] = token

        own_mask: torch.Tensor | None = None
        if not all(own):
            own_mask = on_device(torch.tensor(own, dtype=torch.bool), device)
            drafts = torch.where(own_mask[:, None], drafts, torch.zeros_like(drafts))

        steps = self._arange(device, d)
        positions_all = (start[:, None] + steps).flatten()
        input_ids = torch.cat([bonus.view(-1, 1), drafts], dim=1).flatten()
        params = batch.sampling(rows)
        want_greedy = (
            bool(all(own))
            and (dev_plans is not None and dev_plans.supports_greedy_verify)
            and not getattr(self.sampler, "force_topk", False)
            and all((0.0 <= p.temperature < 1e-6 or p.top_k == 1) for p in params)
        )
        if dev_plans is not None:
            if self._verify_dev_accepts_greedy:
                out_verify = dev_plans.verify_dev(batch, rows, idx, start, start_lb, input_ids, positions_all,
                                                  sync_bucket=plan.bucket, greedy=want_greedy)
            else:
                out_verify = dev_plans.verify_dev(batch, rows, idx, start, start_lb, input_ids, positions_all,
                                                  sync_bucket=plan.bucket)
        else:
            out_verify = None
        if out_verify is None:
            _fallback_sync()
            verify_view = view(rows, [d] * bs, starts, "decode", d)
            verify_kw: dict[str, Any] = {}
            if plan.bucket != 0:
                if not self._verify_accepts_sync_bucket:
                    raise RuntimeError(f"plan@1 verify does not support sync_bucket={plan.bucket}")
                verify_kw["sync_bucket"] = plan.bucket
            if self._verify_accepts_greedy:
                verify_kw["greedy"] = want_greedy
            out_verify = self.plans.verify(batch, verify_view, input_ids, positions_all, **verify_kw)
        first_out, target_hidden = out_verify
        _, _, uptos = state_track
        grids = {-u for u in uptos if u < 0}
        if len(grids) > 1:
            raise ValueError(f"a speculative step's rows track at different grids {sorted(grids)}")
        track_grid = grids.pop() if grids else 0
        slot = self._len_slot & 3
        if device.type == "cuda" and self._len_slot >= 4 and self._events:
            prev_ev = self._events[slot]
            if prev_ev is not None and not prev_ev.query():
                prev_ev.synchronize()
        updated_committed = False
        replayed_greedy = dev_plans.replayed_greedy if dev_plans is not None else False
        if replayed_greedy:
            tokens = first_out.view(bs, d).to(torch.int64)
            matches = (drafts.to(torch.int64) == tokens[:, :-1]).to(torch.int64)
            accept = 1 + matches.cumprod(dim=1).sum(dim=1)
            if own_mask is not None:
                accept = torch.where(own_mask, accept, torch.ones_like(accept))
        else:
            logits = first_out.view(bs, d, -1)
            tokens, accept = self.sampler.accept(logits, drafts, params, start)
            if own_mask is not None:  # placeholder drafts: one token, drawn as a plain decode step draws it
                plain = self.sampler.sample(logits[:, 0], params, starts).to(tokens.dtype)
                tokens[:, 0] = torch.where(own_mask, tokens[:, 0], plain)
                accept = torch.where(own_mask, accept, torch.ones_like(accept))
        last_tok_table = tables.get("last_token")
        post_accept_fn = getattr(self.sampler, "post_accept", None)
        can_fused_post = (
            post_accept_fn is not None
            and async_batch is not None
            and bs > 0
            and all(own)
            and last_tok_table is not None
            and last_tok_table.dtype == torch.int64
            and tokens.dtype == torch.int64
            and tokens.is_contiguous()
            and accept.dtype == torch.int64
            and accept.is_contiguous()
            and start.is_contiguous()
            and idx.is_contiguous()
            and device.type == "cuda"
        )
        last_tok_computed: torch.Tensor | None = None
        if can_fused_post and post_accept_fn is not None and last_tok_table is not None and async_batch is not None:
            out_buf = self._workspace(device, bs).accept_out[slot, :3 * bs]
            commit_steps = out_buf[:bs]
            kept = out_buf[bs:2 * bs]
            extend_last_idx = out_buf[2 * bs:3 * bs]
            post_accept_fn(
                tokens, accept, start, idx, last_tok_table, self._ensure_committed_dev(device),
                commit_steps, kept, extend_last_idx, d, track_grid,
            )
            async_batch.mark_previous(rows)
            self._dev_seeded.update(rows)
            updated_committed = True
        else:
            accept = accept.to(torch.int64)
            commit_steps = accept - 1
            kept = track_steps(start, accept, track_grid) if track_grid else torch.full_like(start, -1)
            last_tok_computed = tokens.gather(1, commit_steps.view(-1, 1)).view(-1)
            if async_batch is not None:
                async_batch.record_dev(rows, idx, last_tok_computed)
            else:
                batch.record(rows, last_tok_computed)
            extend_last_idx = lanes * d + commit_steps
        if not updated_committed and (device.type == "cuda" or self.async_overlap):
            self._ensure_committed_dev(device)[idx] = start + accept
            self._dev_seeded.update(rows)

        # Publish accepted lengths before commit & draft extend so the scheduler unblocks promptly.
        lengths = accept
        event = None
        after_accept = None
        if device.type == "cuda":
            cap = max(bs, int(async_batch.max_rows) if async_batch is not None else 0, 64)
            if not self._pin_lens or self._pin_lens[0].shape[0] < bs:
                self._sync_ring_events()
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

        if self.drafter is not None:
            self.plans.commit(commit_steps, kept)
            step_last_tok = (
                last_tok_computed
                if last_tok_computed is not None
                else (
                    last_tok_table[idx]
                    if (can_fused_post and last_tok_table is not None)
                    else tokens.gather(1, commit_steps.view(-1, 1)).view(-1)
                )
            )
            new_drafts = self.drafter.step_draft(idx, start, accept, step_last_tok, target_hidden)
            tables["spec.drafts"][idx] = new_drafts.to(torch.int64)
        else:
            # When draft_extend replays a captured graph it leaves verify's attention layout untouched,
            # so queue draft_extend first and let commit wait on after_accept to overlap both.
            has_replayed_extend = dev_plans.has_replayed_extend if dev_plans is not None else False
            graph_extend = device.type == "cuda" and has_replayed_extend
            if not graph_extend:
                self.plans.commit(commit_steps, kept)
            out_ext = (dev_plans.draft_extend_fast(bs, tokens.flatten(), extend_last_idx)
                       if dev_plans is not None and has_replayed_extend else None)
            if out_ext is None:
                if graph_extend:
                    self.plans.commit(commit_steps, kept)
                    graph_extend = False
                _fallback_sync()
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
