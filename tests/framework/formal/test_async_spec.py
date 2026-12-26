"""Drive the public speculative decoder with CPU storage and controlled completion events."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from hypothesis import given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule
import msgspec
import pytest
import torch

from core.contracts.columns import Column
from core.contracts.records import AddedRow, BatchPlan, RowDelta, StateAssign, StateOps
from executors.pytorch.spec import Accepted, Speculative, SpecWorkspace, view
from platforms.torch_eager import TorchEagerPlatform
from tests.framework.formal.replay import controls, trace
from worker.batch.unit import PersistentBatch

CPU = torch.device("cpu")


class Event:
    passed = True
    waits = 0

    def query(self) -> bool:
        return self.passed

    def record(self, stream: Any = None) -> None:
        self.passed = False

    def synchronize(self) -> None:
        self.waits += 1
        self.passed = True


def decode(rows: list[int], d: int = 3) -> BatchPlan:
    return msgspec.structs.replace(view(rows, [1]*len(rows), [0]*len(rows), "decode", d),
                                  from_previous=Column.of("u8", [1]*len(rows)))


class Plans:
    """Shape-compatible graph outputs. The sampler chooses the accepted length for each lane."""

    supports_greedy_verify = replayed_greedy = False
    has_replayed_extend = True
    force_topk = 0
    lengths: list[int]

    def supports_dev_spec(self, n: int, steps: int, *, sync_bucket: int) -> bool:
        return sync_bucket >= 0

    def draft_chain_dev(self, batch: Any, n: int, *args: Any, **kw: Any) -> torch.Tensor:
        return torch.zeros(n, 2, dtype=torch.long)

    def draft_decode_dev(self, *args: Any, **kw: Any) -> None:
        raise AssertionError("expected a chain graph")

    def verify_dev(self, batch: Any, rows: list[int], idx: torch.Tensor, start: torch.Tensor, low: list[int],
                   ids: torch.Tensor, pos: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        self.start, self.low = start.tolist(), low
        assert pos.tolist() == [p+i for p in self.start for i in range(3)]
        return torch.zeros(len(ids), 2), torch.zeros(len(ids), 2)

    def accept(self, logits: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(logits.shape[:2], dtype=torch.long), torch.tensor(self.lengths)

    def commit(self, steps: torch.Tensor, kept: torch.Tensor, *, after_event: Any) -> None:
        self.committed = steps.tolist(), kept.tolist(), after_event

    def draft_extend_fast(self, n: int, ids: torch.Tensor, last: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert last.tolist() == [3*i+k-1 for i, k in enumerate(self.lengths)]
        return torch.zeros(n, 2), torch.zeros(n, 2)


class Decoder(Speculative):
    """Route allocations to CPU but exercise decode's four-slot copy, event and commit path."""

    def __init__(self, limit: int = 1024, d: int = 3) -> None:
        self.b = PersistentBatch(TorchEagerPlatform(), 3, limit, 4)
        self.b.apply(RowDelta([AddedRow(i, i+1) for i in range(3)], full=True), StateOps())
        self.graphs = Plans()
        super().__init__(self.graphs, self.b, self.graphs, d, 2, "f32", async_overlap=True)
        self._pin_lens = [torch.empty(3, dtype=torch.long) for _ in range(4)]
        self._events = [Event() for _ in range(4)]
        self._accept_events = [Event() for _ in range(4)]
        self.seed([0, 1, 2], 2)

    def seed(self, rows: list[int], start: int) -> None:
        self.b.speculated(rows, [start]*len(rows))
        self.b.record(rows, torch.zeros(len(rows), dtype=torch.long))
        self._seed_committed_dev(rows, torch.tensor(rows)+1, [start]*len(rows), CPU)

    def _ensure_committed_dev(self, device: torch.device) -> torch.Tensor:
        return super()._ensure_committed_dev(CPU)

    def _arange(self, device: torch.device, n: int) -> torch.Tensor:
        return super()._arange(CPU, n)

    def _row_metadata(self, rows: list[int], values: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return super()._row_metadata(rows, values, CPU)

    def launch(self, rows: list[int], lengths: list[int]) -> Accepted:
        self.graphs.lengths = lengths
        slot = self._len_slot % 4
        bonus: Any = SimpleNamespace(device=torch.device("cuda"), view=torch.zeros(len(rows), dtype=torch.long).view)
        _, _, job = self.decode(decode(rows), rows, [0]*len(rows), bonus, (rows, rows, [-4]*len(rows)),
                                rows_dev=torch.tensor(rows)+1, async_step=bool(self._pending))
        assert job.event is self._events[slot] and job.lengths.data_ptr() == self._pin_lens[slot].data_ptr()
        assert not job.event.query() and not self._accept_events[slot].query()
        kept = [max((i for i in range(k) if (p+i+1) % 4 == 0), default=-1)
                for p, k in zip(self.graphs.start, lengths, strict=True)]
        assert self.graphs.committed == ([k-1 for k in lengths], kept, self._accept_events[slot])
        return job


def test_accept_ring_allocation_and_event_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    s = Decoder()
    s._pin_lens.clear()
    original = torch.empty

    def allocate(*args: Any, **kwargs: Any) -> torch.Tensor:
        kwargs.pop("pin_memory", None)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    jobs: list[Accepted] = []
    for _ in range(5):
        jobs.append(s.launch([1], [2]))
        s.settle()
    assert len(s._pin_lens) == len(s._events) == len(s._accept_events) == 4
    assert len(set(s._events + s._accept_events)) == 8
    assert jobs[0].event is jobs[-1].event and s.b.committed(1) == 12
    s.b.free()


def test_workspace_waits_only_for_the_wrapped_upload() -> None:
    workspace = SpecWorkspace(None, 2, device=CPU)
    workspace.copied = [Event() for _ in range(8)]
    for i in range(8):
        rows, values = workspace.upload([0, 1], [i, i+1])
        assert rows.tolist() == [1, 2] and values.tolist() == [i, i+1]
    assert not any(event.query() for event in workspace.copied)
    assert workspace.upload_1d([12, 14]).tolist() == [12, 14]
    assert [event.waits for event in workspace.copied] == [1] + [0]*7


@settings(max_examples=300, deadline=None)
@given(st.integers(1, 22), st.integers(0, 6), st.integers(2, 7), st.integers(1, 8), st.integers(0, 3))
def test_admission_covers_every_possible_start(lb: int, lag: int, d: int, pages: int, extra: int) -> None:
    s = Decoder(31, d)
    s.b.rows[0].ids["kv.paged"] = list(range(pages))
    event = Event()
    event.record()
    s.pending = Accepted([0], [lb], torch.tensor([1]), event)
    s._row_lb[0], s._row_ub[0] = lb, lb+lag
    extra = min(extra, 8-pages)
    ops = StateOps(assign=[StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, extra]),
                                       Column.of("i32", range(pages, pages+extra)))])
    live = {i for p in range(lb, lb+lag+1) for i in range(p, p+d)}
    fits = all(i < 31 and i // 4 < pages+extra for i in live)
    assert s.can_async_decode(RowDelta(), decode([0], d), CPU, ops) == fits
    s.b.free()


@pytest.mark.parametrize("continuation", [False, True])
def test_prefill_uses_sampled_tails_when_next_tokens_are_absent(continuation: bool) -> None:
    batch = PersistentBatch(TorchEagerPlatform(), 2, 16, 4)
    batch.apply(RowDelta([AddedRow(0, 1), AddedRow(1, 2)], full=True), StateOps())
    rows, counts, starts = [0, 1], [2, 1], [0, 0]
    plan = msgspec.structs.replace(view(rows, counts, starts, "prefill", 3), tokens=Column.of("i64", [1, 2, 3]))
    if continuation:
        plan = msgspec.structs.replace(plan, next_tokens=Column.of("i64", [9, -1]))
    last = torch.tensor([2] if continuation else [1, 2])
    shifted: list[int] = []

    def forward(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(len(last), 2), torch.zeros(3, 2)

    def draft(batch: Any, plan: Any, ids: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        shifted.extend(ids.tolist())
        return torch.zeros(len(last), 2), torch.zeros(len(last), 2)

    plans = SimpleNamespace(prefill_hidden=forward, draft=draft)
    sampler = SimpleNamespace(sample=lambda *_: torch.tensor([8] if continuation else [7, 8]))
    s = Speculative(plans, batch, sampler, 3, 2, "f32")
    sampled, _ = s.prefill(plan, rows, counts, starts, torch.tensor([1, 2, 3]), torch.tensor([0, 1, 0]), last,
                           sample_at=[1] if continuation else None)
    assert sampled.tolist() == ([8] if continuation else [7, 8])
    assert shifted == [2, 9 if continuation else 7, 8]
    assert batch.committed(0) == (None if continuation else 2) and batch.committed(1) == 1
    batch.free()


@pytest.mark.parametrize("fresh", [False, True])
def test_partial_supersession_does_not_reuse_the_old_window(fresh: bool) -> None:
    s = Decoder()
    s.launch([0, 1], [3, 2])
    delta = RowDelta([AddedRow(0, 4)], Column.of("i32", [0])) if fresh else RowDelta()
    s.b.apply(delta, StateOps())
    s.supersede(delta, view([0], [3], [8], "prefill"))
    assert s._row_lb == {1: 3} and s._row_ub == {1: 5} and s._row_has_drafts == {1}
    s.seed([0], 11)
    s.b.rows[0].ids["kv.paged"] = [0, 1, 2]
    assert not s.can_async_decode(RowDelta(), decode([0]), CPU)
    s.b.rows[0].ids["kv.paged"].append(3)
    assert s.can_async_decode(RowDelta(), decode([0]), CPU)
    s.settle()
    assert s.b.committed(0) == 11 and s.b.committed(1) == 4
    s.b.free()


def test_superseded_middle_slots_cannot_hide_a_live_reader() -> None:
    s = Decoder()
    first = s.launch([0], [3])
    for row, removed in [(1, []), (2, [1]), (0, [2])]:
        delta = RowDelta(removed=Column.of("i32", removed))
        plan = decode([row])
        assert s.can_async_decode(delta, plan, CPU)
        assert not s.b.check(delta, plan)
        s.b.apply(delta, StateOps())
        s.supersede(delta, plan, is_async_decode=True)
        s.launch([row], [1])
    assert len(s._pending) == 2 and s._pending[0] is first and s._len_slot == 4
    assert not s.can_async_decode(RowDelta(), decode([0]), CPU)
    assert first.lengths.tolist() == [3] and not first.event.query()
    s.settle()
    assert s.b.committed(0) == 6
    s.b.free()


@dataclass
class Flight:
    slot: int
    lengths: dict[int, int]
    event: Event
    live: set[int]


class OverlapMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.spec = Decoder()
        self.host = [2, 2, 2]
        self.device = self.host.copy()
        self.pending: list[Flight] = []
        self.cursor = 0

    def possibilities(self, r: int) -> set[int]:
        values = {self.host[r]}
        for job in self.pending:
            if r in job.live:
                values = {p+n for p in values for n in range(1, 4)}
        return values

    def can_submit(self) -> bool:
        return len(self.pending) < 3 and all(f.slot != self.cursor % 4 for f in self.pending)

    @precondition(lambda self: self.can_submit())
    @rule(rows=st.lists(st.integers(0, 2), unique=True, min_size=1, max_size=3),
          values=st.lists(st.integers(1, 3), min_size=3, max_size=3))
    def submit(self, rows: list[int], values: list[int]) -> None:
        lengths = {r: values[r] for r in rows}
        job = self.spec.launch(rows, list(lengths.values()))
        assert self.spec.graphs.start == [self.device[r] for r in rows]
        assert self.spec.graphs.low == [min(self.possibilities(r)) for r in rows]
        self.pending.append(Flight(self.cursor % 4, lengths, job.event, set(rows)))
        self.cursor += 1
        for r in rows:
            self.device[r] += lengths[r]

    def collect(self, all_ready: bool) -> None:
        while self.pending and (all_ready or self.pending[0].event.passed):
            first = self.pending.pop(0)
            for r in first.live:
                self.host[r] += first.lengths[r]

    @rule(index=st.integers(0, 2))
    def finish(self, index: int) -> None:
        if index < len(self.pending):
            self.pending[index].event.passed = True

    @rule(row=st.integers(0, 2), start=st.integers(1, 40), full=st.booleans())
    def replace(self, row: int, start: int, full: bool) -> None:
        rows = [0, 1, 2] if full else [row]
        delta = RowDelta([AddedRow(r, 10+r) for r in rows], Column.of("i32", [] if full else rows), full)
        self.spec.b.apply(delta, StateOps())
        self.spec.supersede(delta, view(rows, [1]*len(rows), [0]*len(rows), "prefill"))
        for p in self.pending:
            p.live.difference_update(rows)
        self.pending = [p for p in self.pending if p.live]
        for r in rows:
            self.device[r] = self.host[r] = start
            assert r not in self.spec._dev_seeded
        self.spec.seed(rows, start)

    @invariant()
    def bounded(self) -> None:
        self.collect(False)
        s = self.spec
        s.settle_ready()
        assert s._len_slot == self.cursor
        assert [p.event for p in s._pending] == [s._events[p.slot] for p in self.pending]
        assert s.can_async_decode(RowDelta(), decode([0]), CPU) == (bool(self.pending) and self.can_submit())
        assert s._committed_dev is not None and s._committed_dev[1:].tolist() == self.device
        assert s._row_has_drafts == set(s._row_lb) == set(s._row_ub) == set().union(*(f.live for f in self.pending))
        for r in range(3):
            assert s.b.committed(r) == self.host[r]
            possible = self.possibilities(r)
            assert self.device[r] in possible
            assert s._row_lb.get(r, self.host[r]) == min(possible)
            assert s._row_ub.get(r, self.host[r]) == max(possible)

    def teardown(self) -> None:
        self.collect(True)
        self.spec.settle()
        assert self.host == self.device == [self.spec.b.committed(i) for i in range(3)]
        assert not self.spec._pending and not self.spec._row_lb and not self.spec._row_ub
        self.spec.b.free()


TestOverlap = OverlapMachine.TestCase
TestOverlap.settings = settings(max_examples=100, stateful_step_count=45, deadline=None, derandomize=True)


@pytest.mark.parametrize("case", controls("AcceptRing"))
def test_d2h_wrap_trace(case: str) -> None:
    s = Decoder()
    differs = False
    for state in trace("AcceptRing", case):
        op = state["op"]
        if op in {"A", "B"}:
            row = int(op == "B")
            if s.pending is not None and not s.can_async_decode(RowDelta(), decode([row]), CPU):
                assert case == "mutant-DepthOnly"
                differs = True
                break
            job = s.launch([row], [1])
            differs = job.event is not s._events[state["target"]]
        elif op == "supersede":
            s.supersede(RowDelta(), view([1], [1], [8], "prefill"))
            s.seed([1], 9)
            differs = s.b.committed(1) != state["value"]
        else:
            assert op == "settle"
            s._events[state["target"]].passed = True
            s.settle_ready()
        actual = [s._events.index(p.event) for p in s._pending]
        assert len(actual) == len(set(actual))
        if differs or actual != [(i-1) % 4 for i in sorted(state["pending"])]:
            differs = True
            break
    assert differs == case.startswith("mutant-")
    s.settle()
    s.b.free()


@pytest.mark.parametrize("case", controls("SpecBounds"))
def test_speculative_position_envelope(case: str) -> None:
    s = Decoder(13)
    states = trace("SpecBounds", case)
    s.b.rows[0].ids["kv.paged"] = list(range(states[0]["pages"]))
    differs = False
    for a, b in zip(states, states[1:]):
        if b["op"] == "submit":
            if s.pending is not None and not s.can_async_decode(RowDelta(), decode([0]), CPU):
                assert case in {"mutant-HostOnly", "mutant-NoPages", "mutant-NoContext"}
                differs = True
                break
            s.launch([0], [b["device"]-a["device"]])
        elif b["op"] == "settle":
            s._pending[0].event.passed = True
            s.settle_ready()
        else:
            assert b["op"] == "replace"
            s.supersede(RowDelta(full=True), decode([0]))
            s.seed([0], 1)
            assert not s._pending
        assert s.b.committed(0) == b["host"]
        assert s._committed_dev is not None and s._committed_dev[1].item() == b["device"]
        actual = len(s._pending), s._row_lb.get(0, b["host"]), s._row_ub.get(0, b["host"])
        if actual != (b["depth"], b["low"], b["high"]):
            differs = True
            break
    if not differs:
        s.settle()
        assert not s._pending and s.b.committed(0) == states[-1]["device"]
        if case == "mutant-StallAccept":
            # The model stutters while the real FIFO publishes the completed results.
            differs = s.b.committed(0) != states[-1]["host"] and states[-1]["depth"] > 0
    assert differs == case.startswith("mutant-")
    s.b.free()
