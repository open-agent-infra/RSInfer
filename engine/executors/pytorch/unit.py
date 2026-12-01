# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""``executors.pytorch``: the worker's one executor (``executor@1``), on every torch platform.
Adapted from SGLang's ``ModelRunner`` (srt/model_executor/model_runner.py, e838360;
LICENSE.sglang): the step's plan is picked first, a ready graph bucket for a decode step that
fits it, the eager plan otherwise (``_forward_raw``; stage2-contract.md §9.1), before any state
changes; then the state slots of rows starting from position 0 are cleared and snapshots
restored (``mamba_clear_indices``, copy-on-write sources), the ``ForwardBatch`` inputs are built
(``input_ids``, ``positions``), the plan runs the model with its logits processor, and the
sampler draws at the position of each row's last token (``positions`` for decode,
``seq_lens - 1`` for extend). A graph found stale runs eagerly instead. The rows, their lengths
and their state items come from the scheduler's records instead of ``ScheduleBatch``.

Known prompt continuations need no logits or sample. Those rows still retire with a zero token
count; an older plan without continuation hints retains the behavior of sampling every row.

With CUDA, ``submit`` returns once the step's work is queued (``Step``): the worker takes the
next plan while the device runs this one (one step of overlap, stage2-contract.md §4.4).

A plan without rows is a step in which this rank's scheduling domain has nothing to run while
another has (``sched.domains``): the delta is applied and nothing is sampled. A model whose ranks
compute each step together (``model.idle``: expert parallelism, doc/specs/v1-ds1017.md stage 3) takes
part in it without rows, also when the plan is refused (``Resync``): the other ranks wait for this
one in every layer.
"""

from __future__ import annotations

from array import array
import inspect
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from core.contracts.columns import Column
from core.contracts.plan import Plan, PlanKey, PlanService
from core.contracts.records import BatchPlan, Capacity, Resync, RowDelta, Sampled, StateOps, StepStats
from core.contracts.storage import StoreAttachContext
from executors.pytorch.grammar import GrammarConstraints
from executors.pytorch.penalties import OutputPenalties
from executors.pytorch.spec import Speculative, spec_draft_tokens
from platforms.base import StaleGraph
from unit.runtime.proxy import ServiceProxy, provision_of


def on_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Host ``values`` on ``device`` without waiting for the work queued there: from pinned memory,
    ``non_blocking``, as SGLang's ``ForwardBatch`` copies its inputs. A blocking copy would wait
    for the step still running, and so would the next step's preparation."""
    if device.type != "cuda":
        return values.to(device)
    return values.pin_memory().to(device, non_blocking=True)


_EVENT_RING_SIZE = 32


class Mark:
    """A point in the device work of the steps: a timing CUDA event recorded on the stream, so it
    is passed when the device gets there; on the CPU, where that work runs inside ``submit``, the
    host clock when it is made."""

    def __init__(self, device: torch.device, event: torch.cuda.Event | None = None) -> None:
        self.event = (event if event is not None else torch.cuda.Event(enable_timing=True)) if device.type == "cuda" else None
        self.at = 0.0
        if self.event is not None:
            self.event.record(torch.cuda.current_stream(device))
        else:
            self.at = time.perf_counter()

    def passed(self) -> bool:
        return self.event is None or self.event.query()

    def wait(self) -> None:
        if self.event is not None:
            self.event.synchronize()

    def us_until(self, later: Mark) -> float:
        """Device time from this mark to ``later``; both passed."""
        if self.event is not None and later.event is not None:
            return self.event.elapsed_time(later.event) * 1e3
        return (later.at - self.at) * 1e6


@dataclass(frozen=True)
class Step:
    """``PendingStep``. With CUDA ``submit`` returns once the step's work is queued on the stream:
    the sampled tokens come back through pinned host memory (SGLang's ``copy_done`` event, srt/
    managers/utils.py), so the worker can take the next plan while the device runs this one. On
    the CPU the step has finished when ``submit`` returns."""

    rows: list[int]
    tokens: torch.Tensor
    """The sampled tokens on the host, excluding known continuations: filled once ``end`` is passed."""
    epoch: int
    host_us: float
    begin: Mark
    """Before the step's first device work (the persistent batch's tables)."""
    end: Mark
    """After its last (the copies after the forward)."""
    previous: Mark | None
    """The previous step's ``end``: the device sat idle from there to ``begin``."""
    logits: torch.Tensor
    """The sampled rows' last-token logits (a verify step's ``[rows * D, vocab]``); for evaluation and tests."""
    counts: torch.Tensor | None = None
    """A verify step's accepted lengths on the host (``tokens`` is then ``[rows, D]``); ``None``: one each."""
    sample_mask: list[bool] | None = None
    """Without speculation, rows that need a sampled token; ``None`` means every row."""
    errors: dict[int, str] = field(default_factory=dict)
    """Request-local grammar errors. Their sampled tokens are bookkeeping only."""

    def ready(self) -> bool:
        return self.end.passed()

    def finish(self) -> Sampled:
        self.end.wait()
        if self.counts is None:
            counts = (Column("i32", b"\x01\x00\x00\x00" * len(self.rows)) if self.sample_mask is None
                      else Column.of("i32", [int(v) for v in self.sample_mask]))
            return Sampled(Column.of("i32", self.rows), counts,
                           Column.of("i64", self.tokens.tolist()), self.errors)
        if not self.counts.is_cuda and not self.tokens.is_cuda and self.tokens.ndim == 2:
            counts_list: list[int] = self.counts.tolist()
            flat_toks: list[int] = self.tokens.reshape(-1).tolist()
            d_stride = int(self.tokens.shape[1])
            tok_arr = array("q")
            for idx_row, cnt in enumerate(counts_list):
                base_off = idx_row * d_stride
                tok_arr.extend(flat_toks[base_off : base_off + int(cnt)])
            return Sampled(
                Column("i32", array("i", self.rows).tobytes()),
                Column("i32", array("i", counts_list).tobytes()),
                Column("i64", tok_arr.tobytes()),
                self.errors,
            )
        counts = [int(n) for n in self.counts.tolist()]
        tokens = [int(t) for row, n in zip(self.tokens.tolist(), counts, strict=True) for t in row[:n]]
        return Sampled(Column.of("i32", self.rows), Column.of("i32", counts), Column.of("i64", tokens), self.errors)

    def stats(self) -> StepStats:
        """``device_us`` spans the step's device work, gaps between its kernels included;
        ``idle_before_us`` is the gap since the previous step's work (0 for the first)."""
        self.end.wait()
        idle = self.previous.us_until(self.begin) if self.previous is not None else 0.0
        return StepStats(self.epoch, self.host_us, self.begin.us_until(self.end), max(idle, 0.0))


def check_plan(plan: BatchPlan) -> None:
    """The rules of ``BatchPlan`` (stage2-contract.md §4.2); a plan that breaks them is a bug of
    the scheduler, not a reason to resync."""
    r_seq = plan.rows.values()
    n_rows = len(r_seq)
    nt_seq = plan.num_tokens.values()
    pos_seq = plan.positions.values()
    prev_seq = plan.from_previous.values()
    if not (n_rows == len(nt_seq) == len(pos_seq) == len(prev_seq)):
        raise ValueError("a plan needs one num_tokens, position and from_previous per row")
    if not n_rows or plan.phase not in ("prefill", "mixed", "decode"):
        raise ValueError("a plan needs rows and a valid phase")
    if plan.tokens.dtype != "i64":
        raise ValueError("tokens is an i64 column")
    if len(plan.prompt_lengths) and (plan.prompt_lengths.dtype != "i32" or len(plan.prompt_lengths) != n_rows):
        raise ValueError("prompt_lengths has one i32 per row when present")
    if len(plan.next_tokens) and (plan.next_tokens.dtype != "i64" or len(plan.next_tokens) != n_rows):
        raise ValueError("next_tokens has one i64 per row when present")
    is_decode = plan.phase == "decode"
    seen_rows: set[int] = set()
    need_tokens = 0
    for r, n, p, f in zip(r_seq, nt_seq, pos_seq, prev_seq, strict=True):
        r_i = int(r)
        n_i = int(n)
        p_i = int(p)
        if r_i in seen_rows:
            raise ValueError("a row runs twice in one plan")
        seen_rows.add(r_i)
        if n_i < 1 or p_i < 0:
            raise ValueError("every row runs at least one token from a position >= 0")
        if is_decode and n_i != 1:
            raise ValueError("decode requires exactly one token per row")
        if f:
            if n_i != 1:
                raise ValueError("a from_previous row runs exactly one token")
        else:
            need_tokens += n_i
    if need_tokens != len(plan.tokens):
        raise ValueError("tokens holds the input of every row without from_previous")


class PyTorchExecutor:
    """``executor@1``."""

    def __init__(self, platform: Any, batch: Any, plans: PlanService, sampler: Any, stores: dict[str, Any],
                 spec: Speculative | None = None, idle: Callable[..., None] | None = None,
                 stepped: Callable[[], None] | None = None,
                 grammar: GrammarConstraints | None = None) -> None:
        self.platform, self.batch, self.plans, self.sampler, self.stores = platform, batch, plans, sampler, stores
        self.grammar = grammar if grammar is not None else GrammarConstraints("")
        self.output_penalties = OutputPenalties()
        self.spec = spec
        """Speculation (doc/specs/mtp.md); ``None`` off."""
        self.cache_service: Any = None
        self.pd_transfer: Any = None
        self._set_layer_done_hook: Callable[[Any], None] | None = None
        self.idle = idle
        self._idle_arity = self._callable_arity(idle) if idle is not None else 0
        """The model's part in a step this rank has no rows in (``model.idle``); ``None``: none."""
        self.stepped = stepped
        """What the model does after each forward, outside any graph (``model.stepped``); ``None``: nothing."""
        self.last_end: Mark | None = None
        """The end of the device work of the step submitted last."""
        self.row_index: torch.Tensor | None = None
        """``0 .. n - 1`` on the device, as long as the largest decode step so far."""
        self._dec_h2d_pin: torch.Tensor | None = None
        self._dec_h2d_dev: torch.Tensor | None = None
        self._dec_h2d_events: list[Any] = [None] * 8
        self._meta_1d_pin: torch.Tensor | None = None
        self._meta_1d_events: list[Any] = [None] * 8
        self._meta_1d_cursor = 0
        self._pref_tok_pin: torch.Tensor | None = None
        self._pref_tok_events: list[Any] = [None] * 4
        self.fast_prefill_pos = False
        self._d2h_ring: torch.Tensor | None = None
        self._d2h_spec_ring: torch.Tensor | None = None
        self._event_ring: list[torch.cuda.Event] = []
        self._event_cursor = 0
        if any("cuda" in getattr(d, "capabilities", ()) for d in platform.devices()) and torch.get_num_threads() > 8:
            torch.set_num_threads(8)

    def _mark(self, device: torch.device) -> Mark:
        if device.type != "cuda":
            return Mark(device)
        if not self._event_ring:
            self._event_ring = [torch.cuda.Event(enable_timing=True) for _ in range(_EVENT_RING_SIZE)]
            self._event_cursor = 0
        ev = self._event_ring[self._event_cursor]
        self._event_cursor = (self._event_cursor + 1) % _EVENT_RING_SIZE
        return Mark(device, ev)

    def capacity(self) -> Capacity:
        return Capacity({kind: store.capacity() for kind, store in self.stores.items()})

    def synchronize(self) -> None:
        self.platform.synchronize(0)
        if self.spec is not None:
            self.spec.settle()  # publish surviving starts before a quiesced executor can be unloaded

    def poll_cache(self) -> None:
        """Non-blocking progress for async copy-stream L2 backups/restores and P2P I/O."""
        if self.cache_service is not None:
            self.cache_service.poll()

    @property
    def cache_active(self) -> bool:
        return bool(self.cache_service is not None and getattr(self.cache_service, "has_inflight", False))

    @property
    def cache_enabled(self) -> bool:
        return self.cache_service is not None

    def cache_has_pending(self) -> bool:
        return self.cache_active

    def poll_peer(self) -> None:
        if self.cache_service is not None:
            self.cache_service.poll_peer()

    def quiesce_cache(self) -> None:
        if self.cache_service is not None:
            self.cache_service.quiesce()

    @staticmethod
    def _callable_arity(fn: Callable[..., Any]) -> int:
        params = [p for p in inspect.signature(fn).parameters.values()
                  if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in inspect.signature(fn).parameters.values()):
            return 2
        return min(len(params), 2)

    def _call_idle(self, bucket: int = 0, draft_pre: int = 0) -> None:
        if self.idle is None:
            return
        if self._idle_arity >= 2:
            self.idle(bucket, draft_pre)
        elif self._idle_arity == 1:
            self.idle(bucket)
        else:
            self.idle()

    def submit(self, epoch: int, delta: RowDelta, plan: BatchPlan, state: StateOps) -> Step | Resync:
        start = time.perf_counter()
        if self.spec is None and plan.draft_tokens:
            raise ValueError("a speculative plan reached a worker with speculation off (spec.algorithm)")
        if not len(plan.rows):
            return self._empty(epoch, delta, plan, state, start)
        check_plan(plan)
        async_decode = False
        if self.spec is not None and plan.phase != "prefill":
            if plan.phase == "decode":
                try:
                    spec_dev = self.batch.binding.buffers()["last_token"].device
                except Exception:  # noqa: BLE001
                    spec_dev = None
                async_decode = self.spec.can_async_decode(delta, plan, spec_dev, state=state)
            if not async_decode:
                self.spec.settle()  # check() validates the verify window using the actual accepted length
        reason = self.batch.check(delta, plan)
        if reason:
            draft_pre = max(0, plan.draft_tokens - 2) if (plan.phase == "decode" and plan.bucket >= 0) else 0
            self._call_idle(plan.bucket, draft_pre)  # the step runs on the other ranks, which compute it with this one
            return Resync(reason)
        # A speculative step picks its plans itself (PlanService.verify), after the rows' positions.
        chosen, eager = self._plans(plan) if self.spec is None else (self.plans.get(PlanKey("prefill", 0)),) * 2
        last_token = self.batch.binding.buffers()["last_token"]
        device = last_token.device
        begin = self._mark(device)
        self.batch.apply(delta, state)
        try:
            self.grammar.apply_delta(delta)
            self.output_penalties.apply_delta(delta)
            if self.spec is not None:
                self.spec.supersede(delta, plan, is_async_decode=async_decode)
            return self._run(epoch, plan, state, chosen, eager, last_token, begin, start, async_decode=async_decode)
        except BaseException:
            # The batch is changed and the step did not finish: a step sent after this one (with
            # sched.overlap) would run on half-changed tables. Refuse those until a full delta.
            self.batch.invalidate()
            raise

    def _empty(self, epoch: int, delta: RowDelta, plan: BatchPlan, state: StateOps, start: float) -> Step | Resync:
        """A step without rows on this rank."""
        reason = self.batch.check(delta, plan)
        device = self.batch.binding.buffers()["last_token"].device
        begin = self._mark(device)
        if not reason:
            self.batch.apply(delta, state)
            if self.spec is not None:
                self.spec.supersede(delta, plan)
        try:
            if not reason:
                self.grammar.apply_delta(delta)
                self.output_penalties.apply_delta(delta)
            draft_pre = max(0, plan.draft_tokens - 2) if (plan.phase == "decode" and plan.bucket >= 0) else 0
            self._call_idle(plan.bucket, draft_pre)
        except BaseException:
            self.batch.invalidate()
            raise
        if reason:
            return Resync(reason)
        end, previous = self._mark(device), self.last_end
        self.last_end = end
        return Step([], torch.empty(0, dtype=torch.int64), epoch, (time.perf_counter() - start) * 1e6, begin, end,
                    previous, torch.empty(0))

    def _upload_i64_pair(self, epoch: int, first: Sequence[int], second: Sequence[int],
                         device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(first)
        if device.type != "cuda":
            return (torch.tensor(first, dtype=torch.int64, device=device),
                    torch.tensor(second, dtype=torch.int64, device=device))
        cap = max(n, int(getattr(self.batch, "max_rows", n)), 128)
        if (self._dec_h2d_pin is None or self._dec_h2d_dev is None
                or self._dec_h2d_dev.device != device or self._dec_h2d_pin.shape[2] < n):
            for old_ev in self._dec_h2d_events:
                if old_ev is not None and not old_ev.query():
                    old_ev.synchronize()
            self._dec_h2d_pin = torch.empty((8, 2, cap), dtype=torch.int64, pin_memory=True)
            self._dec_h2d_dev = torch.empty((2, cap), dtype=torch.int64, device=device)
            self._dec_h2d_events = [None] * 8
        slot_idx = epoch & 7
        ev_pair = self._dec_h2d_events[slot_idx]
        if ev_pair is not None and not ev_pair.query():
            ev_pair.synchronize()
        pin_slot = self._dec_h2d_pin[slot_idx][:, :n]
        memoryview(pin_slot[0].numpy()).cast("B")[:] = array("q", first).tobytes()
        memoryview(pin_slot[1].numpy()).cast("B")[:] = array("q", second).tobytes()
        dev_slot = self._dec_h2d_dev[:, :n]
        dev_slot.copy_(pin_slot, non_blocking=True)
        if ev_pair is None:
            ev_pair = torch.cuda.Event()
            self._dec_h2d_events[slot_idx] = ev_pair
        ev_pair.record(torch.cuda.current_stream(device))
        return dev_slot[0], dev_slot[1]

    def _upload_i64_1d(self, values: Sequence[int], device: torch.device) -> torch.Tensor:
        n = len(values)
        if n == 0:
            return torch.empty(0, dtype=torch.int64, device=device)
        if device.type != "cuda":
            return torch.tensor(values, dtype=torch.int64, device=device)
        cap = max(n, int(getattr(self.batch, "max_rows", n)), 128)
        if self._meta_1d_pin is None or self._meta_1d_pin.shape[1] < n:
            for old_ev in self._meta_1d_events:
                if old_ev is not None and not old_ev.query():
                    old_ev.synchronize()
            self._meta_1d_pin = torch.empty((8, cap), dtype=torch.int64, pin_memory=True)
            self._meta_1d_events = [None] * 8
        slot = self._meta_1d_cursor & 7
        self._meta_1d_cursor += 1
        ev_1d = self._meta_1d_events[slot]
        if ev_1d is not None and not ev_1d.query():
            ev_1d.synchronize()
        pin_slot = self._meta_1d_pin[slot, :n]
        memoryview(pin_slot.numpy()).cast("B")[:] = array("q", values).tobytes()
        out = pin_slot.to(device, non_blocking=True)
        if ev_1d is None:
            ev_1d = torch.cuda.Event()
            self._meta_1d_events[slot] = ev_1d
        ev_1d.record(torch.cuda.current_stream(device))
        return out

    def _run(self, epoch: int, plan: BatchPlan, state: StateOps, chosen: Plan, eager: Plan, last_token: torch.Tensor,
             begin: Mark, start: float, *, async_decode: bool = False) -> Step:
        device = last_token.device
        rows = [int(r) for r in plan.rows.values()]
        num_tokens = [int(n) for n in plan.num_tokens.values()]
        positions = [int(p) for p in plan.positions.values()]
        sample_at: list[int] | None = None
        sample_mask: list[bool] | None = None
        if plan.phase != "decode" and len(plan.next_tokens):
            sample_mask = [int(token) < 0 for token in plan.next_tokens.values()]
            if not all(sample_mask):
                sample_at = [i for i, wanted in enumerate(sample_mask) if wanted]
            else:
                sample_mask = None

        # mamba_clear_indices: a row that starts from position 0 has no state yet (its conv runs
        # without an initial state); a row restored from a snapshot or continuing keeps its items.
        restored = {(c.kind, int(d)) for c in state.copy if c.when == "before" for d in c.dst.values()}
        # A from_previous row goes on from its last step: with speculation its plan position is only
        # where it is at least, 0 while its prefill is still in flight (doc/specs/mtp.md).
        from_prev = plan.from_previous.values()
        starting = [r for r, p, f in zip(rows, positions, from_prev, strict=True) if p == 0 and not f]
        if starting:
            for kind, store in self.stores.items():
                ids = self.batch.ids(kind)
                fresh = [i for r in starting for i in ids.get(r, []) if (kind, i) not in restored]
                if fresh:
                    store.clear(fresh)
        self._copies(state, "before")

        rows_dev_cached: torch.Tensor | None = None
        end_dev: torch.Tensor | None = None
        pos: torch.Tensor
        if plan.phase == "decode" and not len(plan.tokens) and all(n == 1 for n in num_tokens) and all(from_prev):
            if self.spec is not None:
                # Speculative decode derives its own starts (host or device-resident) and never reads ``pos``.
                rows_dev_cached = self._upload_i64_1d([r + 1 for r in rows], device)
                pos = rows_dev_cached
            else:
                rows_dev_cached, pos = self._upload_i64_pair(epoch, [r + 1 for r in rows], positions, device)
            input_ids = last_token[rows_dev_cached]
        else:
            n_tok = len(plan.tokens)
            if n_tok == 0:
                given = torch.empty(0, dtype=torch.int64, device=device)
            elif device.type == "cuda" and n_tok <= 65536:
                if self._pref_tok_pin is None or self._pref_tok_pin.shape[1] < n_tok:
                    for old_ev in self._pref_tok_events:
                        if old_ev is not None and not old_ev.query():
                            old_ev.synchronize()
                    self._pref_tok_pin = torch.empty((4, max(n_tok, 65536)), dtype=torch.int64, pin_memory=True)
                    self._pref_tok_events = [None] * 4
                tok_slot = epoch & 3
                ev_tok = self._pref_tok_events[tok_slot]
                if ev_tok is not None and not ev_tok.query():
                    ev_tok.synchronize()
                pin_tok = self._pref_tok_pin[tok_slot][:n_tok]
                if self.fast_prefill_pos:
                    memoryview(pin_tok.numpy()).cast("B")[:] = memoryview(plan.tokens.data)[:n_tok * 8]
                else:
                    mv = memoryview(plan.tokens.data)
                    pin_tok.copy_(torch.frombuffer(mv if not mv.readonly else bytearray(mv), dtype=torch.int64))
                given = pin_tok.to(device, non_blocking=True)
                if ev_tok is None:
                    ev_tok = torch.cuda.Event()
                    self._pref_tok_events[tok_slot] = ev_tok
                ev_tok.record(torch.cuda.current_stream(device))
            else:
                given = on_device(torch.frombuffer(bytearray(plan.tokens.data), dtype=torch.int64), device)
            if not any(from_prev):
                input_ids = given
            else:
                parts: list[torch.Tensor] = []
                offset = 0
                for r, n, prev in zip(rows, num_tokens, from_prev, strict=True):
                    if prev:
                        parts.append(last_token[r + 1:r + 2])
                    else:
                        parts.append(given[offset:offset + n])
                        offset += n
                input_ids = torch.cat(parts)
            if device.type == "cuda" and len(rows) == 1:
                pos = torch.arange(positions[0], positions[0] + num_tokens[0], dtype=torch.int64, device=device)
            elif device.type == "cuda" and self.fast_prefill_pos:
                ends_excl: list[int] = []
                deltas: list[int] = []
                acc_tok = 0
                for p, n in zip(positions, num_tokens, strict=True):
                    deltas.append(p - acc_tok)
                    acc_tok += n
                    ends_excl.append(acc_tok)
                end_dev, delta_dev = self._upload_i64_pair(epoch, ends_excl, deltas, device)
                tok_idx = torch.arange(acc_tok, dtype=torch.int64, device=device)
                seq_dev = torch.searchsorted(end_dev, tok_idx, right=True)
                pos = tok_idx + delta_dev[seq_dev]
            elif device.type == "cuda":
                nt_dev, p0_dev = self._upload_i64_pair(epoch, num_tokens, positions, device)
                total_tok = sum(num_tokens)
                end_dev = torch.cumsum(nt_dev, 0)
                base_dev = end_dev - nt_dev
                seq_dev = torch.repeat_interleave(torch.arange(len(rows), device=device), nt_dev, output_size=total_tok)
                pos = p0_dev[seq_dev] + torch.arange(total_tok, dtype=torch.int64, device=device) - base_dev[seq_dev]
            else:
                pos = on_device(torch.cat([torch.arange(p, p + n) for p, n in zip(positions, num_tokens, strict=True)]),
                                device)
        row_ends: torch.Tensor | None = None
        if plan.phase == "decode":  # one token per row: each row's last token is its only one
            if self.row_index is None or len(self.row_index) < len(rows):
                self.row_index = torch.arange(max(len(rows), int(getattr(self.batch, "max_rows", len(rows)))),
                                              device=device)
            last_index = self.row_index[:len(rows)]
        elif device.type == "cuda" and len(rows) == 1 and sample_at is None:
            last_index = torch.full((1,), num_tokens[0] - 1, dtype=torch.int64, device=device)
        elif end_dev is not None and sample_at is None:
            last_index = end_dev - 1
        else:
            ends: list[int] = []
            acc = 0
            for n in num_tokens:
                acc += n
                ends.append(acc - 1)
            if self.spec is not None and sample_at is not None:
                if end_dev is not None:
                    row_ends = end_dev - 1
                elif device.type == "cuda" and len(rows) == 1:
                    row_ends = torch.full((1,), num_tokens[0] - 1, dtype=torch.int64, device=device)
                else:
                    row_ends = self._upload_i64_1d(ends, device)
            if sample_at is not None:
                ends = [ends[i] for i in sample_at]
            last_index = self._upload_i64_1d(ends, device)

        counts: torch.Tensor | None = None
        lw_hook = (
            self.pd_transfer.notify_layer_done
            if (
                plan.phase != "decode"
                and self.pd_transfer is not None
                and self._set_layer_done_hook is not None
                and getattr(self.pd_transfer, "layerwise_enabled", False)
            )
            else None
        )
        if lw_hook is not None:
            assert self._set_layer_done_hook is not None
            self._set_layer_done_hook(lw_hook)
        try:
            if self.spec is not None and plan.phase == "decode":
                next_token_ids, _, done = self.spec.decode(
                    plan, rows, positions, input_ids, self.batch.track("gdn.slots"),
                    rows_dev=rows_dev_cached, async_step=async_decode, grammar=self.grammar,
                    penalties=self.output_penalties)
                counts, logits = done.lengths, next_token_ids
                if self.stepped is not None:
                    self.stepped()
            elif self.spec is not None:
                sample_pos = (self._upload_i64_1d(sample_at, device)
                              if sample_at else None)
                next_token_ids, logits = self.spec.prefill(
                    plan, rows, num_tokens, positions, input_ids, pos, last_index,
                    sample_at=sample_at, row_ends=row_ends, sample_pos=sample_pos, grammar=self.grammar,
                    penalties=self.output_penalties)
                if self.stepped is not None:
                    self.stepped()
            else:
                try:
                    logits = chosen.run(self.batch, plan, input_ids, pos, last_index)
                except StaleGraph:
                    if chosen is eager or self.plans.required:
                        raise
                    logits = eager.run(self.batch, plan, input_ids, pos, last_index)
                if self.stepped is not None:
                    self.stepped()
                sample_rows = rows if sample_at is None else [rows[i] for i in sample_at]
                if sample_rows:
                    sample_pos = pos if plan.phase == "decode" else pos[last_index]
                    strict = self.grammar.indices(sample_rows)
                    self.grammar.mask(logits, sample_rows, strict)
                    next_token_ids = self.output_penalties.sample(
                        self.sampler, logits, sample_rows, self.batch.sampling(sample_rows), sample_pos)
                    self.grammar.accept(sample_rows, strict, next_token_ids)
                    self.output_penalties.record(sample_rows, next_token_ids)
                    if sample_at is None and rows_dev_cached is not None and hasattr(self.batch, "record_dev"):
                        self.batch.record_dev(sample_rows, rows_dev_cached, next_token_ids)
                    else:
                        self.batch.record(sample_rows, next_token_ids)
                else:
                    next_token_ids = torch.empty(0, dtype=torch.int32, device=device)
        finally:
            if lw_hook is not None and self._set_layer_done_hook is not None:
                self._set_layer_done_hook(None)
        tokens = next_token_ids
        if device.type == "cuda":  # async_d2h: into pinned memory, without waiting for the device
            if counts is None and next_token_ids.ndim == 1:
                n_out = next_token_ids.shape[0]
                cap_out = max(n_out, int(getattr(self.batch, "max_rows", n_out)), 128)
                if (self._d2h_ring is None or self._d2h_ring.dtype != next_token_ids.dtype
                        or self._d2h_ring.shape[1] < n_out):
                    self._d2h_ring = torch.empty((8, cap_out), dtype=next_token_ids.dtype, pin_memory=True)
                tokens = self._d2h_ring[epoch & 7][:n_out]
                tokens.copy_(next_token_ids, non_blocking=True)
            elif counts is not None and next_token_ids.ndim == 2:
                n_out, d_out = next_token_ids.shape
                cap_out = max(n_out, int(getattr(self.batch, "max_rows", n_out)), 128)
                if (self._d2h_spec_ring is None or self._d2h_spec_ring.dtype != next_token_ids.dtype
                        or self._d2h_spec_ring.shape[1] < n_out or self._d2h_spec_ring.shape[2] < d_out):
                    self._d2h_spec_ring = torch.empty((8, cap_out, d_out), dtype=next_token_ids.dtype, pin_memory=True)
                tokens = self._d2h_spec_ring[epoch & 7][:n_out, :d_out]
                tokens.copy_(next_token_ids, non_blocking=True)
            else:
                tokens = torch.empty(next_token_ids.shape, dtype=next_token_ids.dtype, pin_memory=True)
                tokens.copy_(next_token_ids, non_blocking=True)
        self._copies(state, "after")
        end, previous = self._mark(device), self.last_end
        self.last_end = end
        host_us = (time.perf_counter() - start) * 1e6
        return Step(rows, tokens, epoch, host_us, begin, end, previous, logits, counts, sample_mask,
                    self.grammar.errors(rows))

    def _plans(self, plan: BatchPlan) -> tuple[Plan, Plan]:
        """The step's plan and the eager one. A decode step takes the smallest ready graph bucket
        that holds its rows; any other step, or one no graph holds, the eager plan (bucket 0),
        unless the plans require graphs. For multi-domain EP, ``plan.bucket < 0`` forces eager and
        ``plan.bucket > 0`` synchronizes all ranks onto the same bucket."""
        phase = "decode" if plan.phase == "decode" else "prefill"
        eager = self.plans.get(PlanKey(phase, 0))
        if phase != "decode" or plan.bucket < 0:
            return eager, eager
        need = max(len(plan.rows), plan.bucket)
        fits = [b for b in self.plans.buckets(phase) if b >= need]
        if not fits and self.plans.required:
            raise StaleGraph(f"no ready decode graph holds {need} rows, and graphs are required; "
                             "no state was changed")
        return (self.plans.get(PlanKey(phase, min(fits))) if fits else eager), eager

    def _copies(self, state: StateOps, when: str) -> None:
        for c in state.copy:
            if c.when == when:
                self.stores[c.kind].copy([int(x) for x in c.src.values()], [int(x) for x in c.dst.values()])


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        model = ctx.use("model@1")
        stores = dict(model.stores)  # every kind the model's layers store
        batch, plans, sampler = ctx.use("worker.batch@1"), ctx.use("plan@1"), ctx.use("layers.sampler@1")
        draft_tokens = spec_draft_tokens(config)
        spec = None
        if draft_tokens:
            if not getattr(model, "draft_tokens", 0):
                raise ValueError(f"spec.algorithm = {config['spec.algorithm']!r}: the model drafts no tokens")
            spec = Speculative(plans, batch, sampler, draft_tokens, model.hidden_size, model.dtype,
                               async_overlap=bool(config["spec.async_overlap"]),
                               catalog=ctx.get("kernels.catalog@1"))
            ctx.on_config("spec.async_overlap", lambda value, s=spec: setattr(s, "async_overlap", bool(value)))
        eager_idle = getattr(model, "idle", None)
        replay_idle = getattr(plans, "replay_idle", None)
        replay_accepts_bucket = (
            replay_idle is not None and PyTorchExecutor._callable_arity(replay_idle) >= 2
        )
        eager_accepts_draft_pre = (
            eager_idle is not None and "draft_pre" in inspect.signature(eager_idle).parameters
        )

        def idle(bucket: int = 0, draft_pre: int = 0) -> None:
            if eager_idle is not None:
                if replay_idle is not None:
                    if replay_accepts_bucket:
                        if replay_idle(batch, bucket):
                            return
                    elif bucket <= 0 and replay_idle():
                        return
                if eager_accepts_draft_pre:
                    eager_idle(draft_pre=draft_pre)
                else:
                    eager_idle()

        executor = PyTorchExecutor(ctx.platform, batch, plans, sampler, stores, spec,
                                   idle if eager_idle is not None else None, getattr(model, "stepped", None),
                                   GrammarConstraints(config["grammar.tokenizer_path"]))
        executor._set_layer_done_hook = getattr(model, "set_layer_done_hook", None)
        fast_pos = bool(config["executor.fast_prefill_pos"])
        executor.fast_prefill_pos = fast_pos
        if spec is not None:
            spec.fast_prefill_pos = fast_pos

        def _set_fast_prefill_pos(value: Any) -> None:
            flag = bool(value)
            executor.fast_prefill_pos = flag
            if spec is not None:
                spec.fast_prefill_pos = flag

        ctx.on_config("executor.fast_prefill_pos", _set_fast_prefill_pos)
        host_cache = ctx.get("state.host_cache@1")
        pd_transfer = ctx.get("state.pd_transfer@1")
        hc_enabled = host_cache is not None and getattr(host_cache, "enabled", False)
        pd_enabled = pd_transfer is not None and getattr(pd_transfer, "enabled", False)
        if hc_enabled or pd_enabled:
            kv_store = stores.get("kv.paged")
            page_size = int(getattr(kv_store, "page_size", 64)) if kv_store is not None else 64
            opt_fn: Any = getattr(model, "optional_state_layers", None)
            if callable(opt_fn):
                optional_layers = frozenset(int(x) for x in cast(Callable[[int], Sequence[int]], opt_fn)(draft_tokens))
            else:
                draft_layer = getattr(model, "draft_layer", None) if draft_tokens else None
                optional_layers = frozenset({int(draft_layer)}) if draft_layer is not None else frozenset()
            raw_prefixes = getattr(model, "draft_weight_prefixes", ("mtp.",))
            exclude_weight_prefixes = tuple(str(p) for p in raw_prefixes if p) if draft_tokens else ()

            def _token_factory(*, exclude_speculative: bool = False,
                               opt_layers: frozenset[int] = frozenset()) -> Callable[[], str]:
                return _make_compute_token_provider(
                    model, plans, sampler, executor,
                    exclude_speculative=exclude_speculative,
                    optional_layers=opt_layers,
                )

            attach_ctx = StoreAttachContext(
                stores=stores,
                synchronize=executor.synchronize,
                page_size=page_size,
                optional_layers=optional_layers,
                exclude_weight_prefixes=exclude_weight_prefixes,
                make_compute_token=_token_factory,
            )
            if hc_enabled:
                assert host_cache is not None
                raw_hc = provision_of(host_cache).target() if isinstance(host_cache, ServiceProxy) else host_cache
                if callable(getattr(raw_hc, "attach", None)):
                    ctx.effect(lambda hc=host_cache, ac=attach_ctx: hc.attach(ac),
                               label="host cache store attachment")
                else:
                    hc_token_fn = _token_factory()
                    attach_params = inspect.signature(raw_hc.attach_stores).parameters
                    accepts_token = "compute_token" in attach_params or any(
                        p.kind is inspect.Parameter.VAR_KEYWORD for p in attach_params.values()
                    )
                    if accepts_token:
                        ctx.effect(lambda: host_cache.attach_stores(stores, executor.synchronize,
                                                                    compute_token=hc_token_fn),
                                   label="host cache store attachment")
                    else:
                        ctx.effect(lambda: host_cache.attach_stores(stores, executor.synchronize),
                                   label="host cache store attachment")
                executor.cache_service = host_cache

            if pd_enabled:
                assert pd_transfer is not None
                raw_pd = provision_of(pd_transfer).target() if isinstance(pd_transfer, ServiceProxy) else pd_transfer
                if callable(getattr(raw_pd, "attach", None)):
                    ctx.effect(lambda pd=pd_transfer, ac=attach_ctx: pd.attach(ac),
                               label="pd transfer store attachment")
                else:
                    pd_token_fn = _token_factory(exclude_speculative=True, opt_layers=optional_layers)
                    pd_params = inspect.signature(raw_pd.attach_stores).parameters
                    has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in pd_params.values())
                    pd_kwargs: dict[str, Any] = {
                        "page_size": page_size,
                        "optional_layers": optional_layers,
                    }
                    if "compute_token" in pd_params or has_varkw:
                        pd_kwargs["compute_token"] = pd_token_fn
                    if "exclude_weight_prefixes" in pd_params or has_varkw:
                        pd_kwargs["exclude_weight_prefixes"] = exclude_weight_prefixes
                    ctx.effect(
                        lambda: pd_transfer.attach_stores(stores, executor.synchronize, **pd_kwargs),
                        label="pd transfer store attachment",
                    )
                executor.pd_transfer = pd_transfer
        ctx.provide("executor@1", executor)


_BASE_SKIP_ATTRS = frozenset({
    "stores",
    "weights",
    "kv",
    "gdn_states",
    "swa_states",
    "holder",
    "batch",
    "cache_service",
    "_views",
    "_cached",
    # Lazy per-step / per-bucket runtime operator caches populated after the first forward pass:
    # must not alter compute_digest between a warm engine (after hot-install) and a freshly booted peer.
    "operators",
    "meta",
    "_meta",
    "buckets",
    "workspace",
    "_workspace",
})

_SPEC_SKIP_ATTRS = frozenset({
    "spec",
    "verify_graphs",
    "draft_graphs",
    "draft_chain_graphs",
    "idle_graph",
    "replayed",
    "_prepared_prefill",
    "verify_metadata",
})


def _make_compute_token_provider(
    *objects: Any,
    exclude_speculative: bool = False,
    optional_layers: frozenset[int] = frozenset(),
) -> Callable[[], str]:
    """Return an O(1) cached ``() -> str`` compute-token provider with zero steady-state reflection.

    Discovers all ``ServiceProxy`` and ``kernels.catalog@1`` handles once at attach time; steady-state
    calls check only a flat tuple of ``id(provision_of(p).target())`` and ``catalog.version`` (<1 us)
    and recompute ``_compute_token`` (refreshing handles) only when a unit hot-reloads.
    """
    skip_attrs = _BASE_SKIP_ATTRS | (_SPEC_SKIP_ATTRS if exclude_speculative else frozenset())

    def _collect_handles() -> tuple[tuple[ServiceProxy, ...], tuple[Any, ...]]:
        proxies: list[ServiceProxy] = []
        catalogs: list[Any] = []
        seen_proxies: set[int] = set()
        seen_objs: set[int] = set()
        seen_cats: set[int] = set()

        def _scan(obj: Any, depth: int = 0) -> None:
            if obj is None or depth > 5:
                return
            if isinstance(obj, (bool, int, float, str, bytes, bytearray, torch.Tensor)):
                return
            if isinstance(obj, ServiceProxy):
                pid = id(obj)
                if pid not in seen_proxies:
                    seen_proxies.add(pid)
                    proxies.append(obj)
                raw = provision_of(obj).target()
            else:
                raw = obj
            oid = id(raw)
            if oid in seen_objs:
                return
            seen_objs.add(oid)
            if isinstance(raw, dict):
                for v in raw.values():
                    _scan(v, depth + 1)
                return
            if isinstance(raw, (list, tuple)):
                for v in raw:
                    _scan(v, depth + 1)
                return
            mod = getattr(type(raw), "__module__", "") or ""
            if mod.startswith(_SKIP_MODULE_PREFIXES):
                return
            if callable(getattr(raw, "definitions", None)) and callable(getattr(raw, "solutions", None)):
                if oid not in seen_cats:
                    seen_cats.add(oid)
                    catalogs.append(raw)
                return
            try:
                attrs = vars(raw)
            except TypeError:
                return
            for name, val in attrs.items():
                if name in skip_attrs:
                    continue
                if isinstance(val, ServiceProxy):
                    _scan(val, depth + 1)
                elif isinstance(val, (dict, list, tuple)):
                    _scan(val, depth + 1)
                elif val is not None and not isinstance(val, (bool, int, float, str, bytes, bytearray, torch.Tensor)):
                    vmod = getattr(type(val), "__module__", "") or ""
                    if vmod and not vmod.startswith(_SKIP_MODULE_PREFIXES):
                        _scan(val, depth + 1)

        for o in objects:
            _scan(o, 0)
        return tuple(proxies), tuple(catalogs)

    proxies, catalogs = _collect_handles()
    state: list[Any] = [
        proxies,
        catalogs,
        (*(id(provision_of(p).target()) for p in proxies), *(getattr(c, "version", 0) for c in catalogs)),
        _compute_token(*objects, exclude_speculative=exclude_speculative, optional_layers=optional_layers),
    ]

    def _get() -> str:
        cur_proxies: tuple[ServiceProxy, ...] = state[0]
        cur_catalogs: tuple[Any, ...] = state[1]
        key = (
            *(id(provision_of(p).target()) for p in cur_proxies),
            *(getattr(c, "version", 0) for c in cur_catalogs),
        )
        if state[2] != key:
            new_proxies, new_catalogs = _collect_handles()
            state[0] = new_proxies
            state[1] = new_catalogs
            state[3] = _compute_token(
                *objects, exclude_speculative=exclude_speculative, optional_layers=optional_layers
            )
            state[2] = (
                *(id(provision_of(p).target()) for p in new_proxies),
                *(getattr(c, "version", 0) for c in new_catalogs),
            )
        return str(state[3])

    return _get


def _canonical_value(value: Any, _depth: int = 0) -> Any:
    """Recursively convert model/backend config objects to deterministic JSON-serializable primitives."""
    import dataclasses
    import enum
    from pathlib import Path
    import msgspec

    if _depth > 8 or value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_canonical_value(v, _depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical_value(v, _depth + 1) for v in value), key=repr)
    if isinstance(value, dict):
        return {str(k): _canonical_value(v, _depth + 1) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _canonical_value(getattr(value, f.name), _depth + 1)
            for f in sorted(dataclasses.fields(value), key=lambda f: f.name)
        }
    if isinstance(value, msgspec.Struct):
        return _canonical_value(msgspec.to_builtins(value), _depth + 1)
    return repr(value)


_COMPUTE_SOURCE_EXTS = frozenset({".py", ".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp"})
_SKIP_MODULE_PREFIXES = ("builtins", "torch", "state.", "core.state.", "worker.batch", "core.ipc.", "unit.runtime.", "platforms.")


def _find_unit_dir(path: Any) -> Any:
    """Walk upward (at most 4 levels) to find the enclosing unit directory containing ``unit.toml``."""
    cur = path.parent
    for _ in range(4):
        if (cur / "unit.toml").is_file():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _collect_source_files_from_path(p: Any, seen_files: dict[str, bytes], fallbacks: list[str]) -> None:
    if "site-packages" in p.parts or "dist-packages" in p.parts:
        return
    unit_dir = _find_unit_dir(p)
    if unit_dir is not None:
        prefix = f"{unit_dir.parent.name}/{unit_dir.name}"
        for f in sorted(unit_dir.rglob("*")):
            if (
                f.is_file()
                and f.suffix in _COMPUTE_SOURCE_EXTS
                and "__pycache__" not in f.parts
            ):
                key = f"{prefix}/{f.relative_to(unit_dir).as_posix()}"
                if key not in seen_files:
                    try:
                        seen_files[key] = f.read_bytes()
                    except OSError:
                        fallbacks.append(key)
    else:
        key = p.name
        if key not in seen_files:
            try:
                seen_files[key] = p.read_bytes()
            except OSError:
                fallbacks.append(key)


def _collect_source_files(obj: Any, seen_files: dict[str, bytes], fallbacks: list[str]) -> None:
    """Record path-independent ``(unit_rel_path, bytes)`` for the compute unit owning ``obj``."""
    from pathlib import Path

    target = obj if isinstance(obj, type) or inspect.isfunction(obj) or inspect.ismethod(obj) else type(obj)
    try:
        src = inspect.getsourcefile(target)
    except TypeError:
        src = None
    if not src:
        mod = getattr(target, "__module__", "")
        qual = getattr(target, "__qualname__", repr(target))
        fallbacks.append(f"{mod}.{qual}")
        return
    _collect_source_files_from_path(Path(src).resolve(), seen_files, fallbacks)


def _strip_spec_resolved(phase_map: Any) -> Any:
    """Remove speculative-only kernel selections (verify/commit/draft, attn prefill-in-decode) from a resolved phase."""
    if not isinstance(phase_map, dict):
        return _canonical_value(phase_map)
    out: dict[str, Any] = {}
    for bname, chosen in sorted(phase_map.items(), key=lambda kv: str(kv[0])):
        bname_s = str(bname)
        if isinstance(chosen, dict):
            kept: dict[str, Any] = {}
            is_attn = "attn" in bname_s
            for k, v in sorted(chosen.items(), key=lambda kv: str(kv[0])):
                ks = str(k)
                if "verify" in ks or "commit_states" in ks or "draft" in ks:
                    continue
                if is_attn and ("prefill" in ks or "extend" in ks):
                    continue
                kept[ks] = _canonical_value(v)
            out[bname_s] = kept
        else:
            out[bname_s] = _canonical_value(chosen)
    return out


def _compute_token(
    *objects: Any,
    exclude_speculative: bool = False,
    optional_layers: frozenset[int] = frozenset(),
) -> str:
    """Deterministic digest of ALL loaded compute units (model, layers, kernels, plans, sampler,
    executor), registered ``kernels.catalog@1`` implementations (``.py/.cu/.cuh/.cpp/.h``),
    ``plans.resolved`` kernel selections, and effective model/backend compute configuration.

    Identical across independent workers running the same code and compute configuration so L3/P2P
    sharing works, and automatically changes when ANY layer/kernel/model code is hot-reloaded or
    when any computation-affecting config parameter (e.g. ``rms_norm_eps``, backend choice) differs.

    When ``exclude_speculative=True`` (used by heterogeneous PD disaggregation where P disables
    EAGLE/MTP and D enables it), speculative-only fields (``optional_layers``, ``draft_tokens``,
    ``backend.*.speculative``, ``plans.resolved['verify']``, speculative decode/graph kernel keys,
    and ``executor.spec``) are omitted while preserving full main-model compute validation.
    """
    import hashlib
    import json

    seen_files: dict[str, bytes] = {}
    fallbacks: list[str] = []
    config_parts: list[Any] = []
    visited: set[int] = set()
    catalogs: list[Any] = []
    skip_attrs = _BASE_SKIP_ATTRS | (_SPEC_SKIP_ATTRS if exclude_speculative else frozenset())

    def _visit(obj: Any, depth: int = 0) -> None:
        if obj is None or depth > 6:
            return
        if isinstance(obj, (bool, int, float, str, bytes, bytearray, torch.Tensor)):
            return
        raw = provision_of(obj).target() if isinstance(obj, ServiceProxy) else obj
        oid = id(raw)
        if oid in visited:
            return
        visited.add(oid)

        if isinstance(raw, dict):
            for v in raw.values():
                _visit(v, depth + 1)
            return
        if isinstance(raw, (list, tuple, set, frozenset)):
            for v in raw:
                _visit(v, depth + 1)
            return

        cls = type(raw)
        mod = getattr(cls, "__module__", "") or ""
        if mod.startswith(_SKIP_MODULE_PREFIXES):
            return

        _collect_source_files(raw, seen_files, fallbacks)

        # Detect kernels.catalog@1 instances so we hash all registered kernel implementations.
        if callable(getattr(raw, "definitions", None)) and callable(getattr(raw, "solutions", None)) and callable(getattr(raw, "resolve", None)):
            catalogs.append(raw)
            return

        try:
            attrs = vars(raw)
        except TypeError:
            return
        for name, val in attrs.items():
            if name in skip_attrs:
                continue
            if isinstance(val, ServiceProxy):
                _visit(val, depth + 1)
            elif isinstance(val, (dict, list, tuple)):
                _visit(val, depth + 1)
            elif val is not None and not isinstance(val, (bool, int, float, str, bytes, bytearray, torch.Tensor)):
                vmod = getattr(type(val), "__module__", "") or ""
                if vmod and not vmod.startswith(_SKIP_MODULE_PREFIXES):
                    _visit(val, depth + 1)

    model = objects[0] if objects else None
    plans = objects[1] if len(objects) > 1 else None
    raw_model = provision_of(model).target() if isinstance(model, ServiceProxy) else model
    if raw_model is not None:
        model_cfg = getattr(raw_model, "cfg", None)
        if model_cfg is not None:
            config_parts.append(("model.cfg", _canonical_value(model_cfg)))
        model_dtype = getattr(raw_model, "dtype", None)
        if model_dtype is not None:
            config_parts.append(("model.dtype", str(model_dtype)))
        if not exclude_speculative:
            draft_tokens = getattr(raw_model, "draft_tokens", None)
            if draft_tokens is not None:
                config_parts.append(("model.draft_tokens", int(draft_tokens)))
        assembly = getattr(raw_model, "assembly", None)
        if assembly is not None:
            raw_layers = getattr(assembly, "layers", None)
            raw_states = getattr(assembly, "states", None)
            if exclude_speculative and optional_layers:
                if isinstance(raw_layers, (list, tuple)):
                    raw_layers = [lyr for idx, lyr in enumerate(raw_layers) if idx not in optional_layers]
                if isinstance(raw_states, (list, tuple)):
                    raw_states = [st for st in raw_states if int(getattr(st, "layer", -1)) not in optional_layers]
            config_parts.append(("model.assembly.layers", _canonical_value(raw_layers)))
            config_parts.append(("model.assembly.states", _canonical_value(raw_states)))
        backends = getattr(raw_model, "backends", None)
        if isinstance(backends, dict):
            backend_attrs = ("cfg", "dtype", "backend") if exclude_speculative else ("cfg", "dtype", "speculative", "backend")
            for bname in sorted(backends):
                bobj = backends[bname]
                _visit(bobj, 1)
                raw_b = provision_of(bobj).target() if isinstance(bobj, ServiceProxy) else bobj
                for attr in backend_attrs:
                    val = getattr(raw_b, attr, None)
                    if val is not None and isinstance(val, (bool, int, float, str)):
                        config_parts.append((f"backend.{bname}.{attr}", val))

    raw_plans = provision_of(plans).target() if isinstance(plans, ServiceProxy) else plans
    if raw_plans is not None:
        resolved = getattr(raw_plans, "resolved", None)
        if isinstance(resolved, dict) and resolved:
            if exclude_speculative:
                kept_resolved: dict[str, Any] = {}
                for k in ("prefill", "states"):
                    if k in resolved:
                        kept_resolved[k] = _canonical_value(resolved[k])
                for k in ("decode", "graph"):
                    if k in resolved:
                        kept_resolved[k] = _strip_spec_resolved(resolved[k])
            else:
                kept_resolved = {
                    k: _canonical_value(resolved[k])
                    for k in ("prefill", "decode", "graph", "states", "verify")
                    if k in resolved
                }
            if kept_resolved:
                config_parts.append(("plans.resolved", kept_resolved))

    for obj in objects:
        _visit(obj, 0)

    # Hash all registered kernel implementations & catalog sources discovered via kernels.catalog@1.
    import sys
    from pathlib import Path

    kernel_ids: set[tuple[str, str]] = set()
    for cat in catalogs:
        try:
            src_units = cat.sources()
        except Exception:
            src_units = ()
        for unit_name in src_units:
            mod = sys.modules.get(f"{unit_name}.unit") or sys.modules.get(str(unit_name))
            mfile = getattr(mod, "__file__", None) if mod is not None else None
            if isinstance(mfile, str) and mfile:
                _collect_source_files_from_path(Path(mfile).resolve(), seen_files, fallbacks)
        try:
            defs = cat.definitions()
        except Exception:
            defs = ()
        for d in defs:
            dname = getattr(d, "name", "")
            try:
                sols = cat.solutions(dname)
            except Exception:
                sols = ()
            for sol in sols:
                kernel_ids.add((str(dname), str(sol)))
                try:
                    fn = cat.resolve(sol)
                except Exception:
                    continue
                _collect_source_files(fn, seen_files, fallbacks)
    if kernel_ids:
        config_parts.append(("kernels.registered", sorted(kernel_ids)))

    h = hashlib.sha256()
    for key in sorted(seen_files):
        h.update(key.encode())
        h.update(b"\x00")
        h.update(seen_files[key])
        h.update(b"\x00")
    if config_parts:
        h.update(b"config\x00")
        h.update(json.dumps(config_parts, sort_keys=True, separators=(",", ":")).encode())
        h.update(b"\x00")
    for fb in sorted(set(fallbacks)):
        h.update(fb.encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]
