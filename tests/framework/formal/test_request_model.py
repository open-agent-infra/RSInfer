"""Check stream output independently from physical retirement and row lifetimes."""
from __future__ import annotations

from dataclasses import dataclass, field

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule
import pytest

from core.contracts.records import Sampled
from core.contracts.requests import TokenEvents
from core.state.alloc.radix import RadixLedger
from sched.reqs.unit import RequestTable
from tests.framework.formal.plane import KV, Plane, request, samples
from tests.framework.formal.replay import controls, trace


@pytest.mark.covers(edges=("data", "state"), kinds=("logic", "state"))
@pytest.mark.parametrize("case", controls("Requests"))
def test_request_trace(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Plane(cached=True, draft=3)
    ledger = p.ledgers[0]
    assert isinstance(ledger, RadixLedger)
    p.submit(request(limit=4, stop=[9]))
    r = p.table.requests[1]
    sample = p.table.sample
    protected = False

    def observe(epoch: int, identity: str, sampled: Sampled) -> TokenEvents:
        nonlocal protected
        events = sample(epoch, identity, sampled)
        if r.finished():
            assert epoch in r.pending
            with pytest.raises(ValueError, match="in flight"):
                p.table.reap(1)
            protected = True
        return events

    monkeypatch.setattr(p.table, "sample", observe)
    diverged = False
    for s in trace("Requests", case)[1:]:
        op = s["op"]
        if op == "Send":
            if r.finished():
                assert not p.loop._plan()
                diverged = True
                break
            e = p.plan()
            plan, delta, ops = p.read_plan(0, e)
            f = p.loop.flights[-1]
            assert e == s["sent"] and delta.full == (e == 1)
            assert list(plan.positions.values()) == [r.computed]
            assert list(plan.num_tokens.values()) == [2 if e == 1 else 1]
            assert f.counts == {0: 2 if e == 1 else 3}
            assert sum(len(a.ids) for a in ops.assign if a.kind == KV) == (6 if e == 1 else 0)
            assert len(ledger.items(1)[KV]) * 2 >= ledger.holdings[1].position
            previous = bool(list(plan.from_previous.values())[0])
            assert len(plan.tokens) == (0 if previous else 2 if e == 1 else 1)
            diverged = (previous != s["previous"] or ledger.holdings[1].position != s["upto"]
                        or len(r.pending) != s["pendingCount"])
        elif op == "Cancel":
            p.submit(cancel=[1])
        elif op == "Sample":
            # The scheduler executes Sample and Retire together. Compare the two
            # projections at their respective abstract observation points.
            payload = [9 if i == s["stop"] else 7 for i in range(1, s["count"] + 1)]
            p.answer(0, s["done"] + 1, samples(tokens=payload))
            diverged = ((p.loop.fault is not None) != s["fault"] or len(r.output_ids) != s["visible"]
                        or (r.finished_reason or "") != s["reason"])
        elif op == "Retire":
            diverged = r.computed != s["computed"]
        else:
            assert op == "Reap"
            if s["sampled"] and not s["fault"]:
                assert protected
                diverged = True
            elif r.pending:
                with pytest.raises(ValueError, match="in flight"):
                    p.table.reap(1)
                diverged = True
            else:
                assert p.table.get(1) is None
        if diverged:
            break
        p.check()
    assert diverged == case.startswith("mutant-")


@dataclass
class Client:
    limit: int
    stop: set[int]
    output: list[int] = field(default_factory=list)
    reason: str | None = None
    computed: int = 0

    def accept(self, chunk: list[int]) -> list[int]:
        start = len(self.output)
        for t in chunk:
            if self.reason:
                break
            self.output.append(t)
            if t in self.stop:
                self.reason = "stop"
            elif len(self.output) == self.limit:
                self.reason = "length"
        return self.output[start:]


def unpack(event: TokenEvents) -> dict[int, list[int]]:
    ids = [int(i) for i in event.requests.values()]
    offsets = [int(i) for i in event.offsets.values()]
    tokens = [int(i) for i in event.tokens.values()]
    assert len(ids) == len(set(ids)) and len(offsets) == len(ids) + 1
    assert offsets == sorted(offsets) and offsets[0] == 0 and offsets[-1] == len(tokens)
    return {rid: tokens[offsets[i]:offsets[i+1]] for i, rid in enumerate(ids)}


class Lifecycle(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.table = RequestTable()
        self.clients: dict[int, Client] = {}
        self.epoch = 0
        self.rows: dict[int, dict[int, int]] = {}
        self.advances: dict[int, dict[int, int]] = {}

    @rule(rid=st.integers(1, 3), limit=st.integers(1, 6), stop=st.booleans())
    def add(self, rid: int, limit: int, stop: bool) -> None:
        spec = request(rid, limit=limit, stop=[9] if stop else [])
        result = self.table.add(spec)
        if rid in self.clients:
            assert not result.ok
        else:
            r = result.unwrap()
            assert isinstance(r.prompt_tokens, memoryview)
            assert r.prompt_tokens.readonly and r.prompt_tokens.obj is spec.prompt.data
            self.clients[rid] = Client(limit, set(spec.stop_token_ids))

    @precondition(lambda self: len(self.rows) < 2 and any(not c.reason for c in self.clients.values()))
    @rule(reverse=st.booleans())
    def start(self, reverse: bool) -> None:
        ids = sorted((rid for rid, c in self.clients.items() if not c.reason), reverse=reverse)
        self.epoch += 1
        mapping = {rid - 1: rid for rid in ids}
        self.rows[self.epoch] = mapping.copy()
        self.table.start_step(self.epoch, mapping, dict.fromkeys(mapping, 2))
        mapping.clear()
        with pytest.raises(ValueError, match="increase"):
            self.table.start_step(self.epoch, {})

    @precondition(lambda self: bool(self.rows) and min(self.rows) not in self.advances)
    @rule(data=st.data(), fast=st.booleans())
    def sample(self, data: st.DataObject, fast: bool) -> None:
        e = min(self.rows)
        mapping = self.rows[e]
        order = data.draw(st.permutations(list(mapping)))
        batches = {row: data.draw(st.lists(st.integers(6, 9), min_size=1, max_size=1 if fast else 4))
                   for row in order}
        advances = self.advances[e] = {row: len(v) for row, v in batches.items()}
        wire = samples(order, [t for row in order for t in batches[row]], list(advances.values()))
        got = self.table.sample(e, "id", wire)
        expected, finished = {}, {}
        for row in order:
            rid = mapping[row]
            c = self.clients[rid]
            if emitted := c.accept(batches[row]):
                expected[rid] = emitted

                if c.reason:
                    finished[rid] = c.reason
        assert unpack(got) == expected and got.finished == finished
        assert not unpack(self.table.sample(e, "id", wire))

    @precondition(lambda self: bool(self.rows))
    @rule()
    def retire(self) -> None:
        e = min(self.rows)
        advanced = self.advances.pop(e, None)
        rows = self.rows.pop(e)
        ready = set()
        for row, rid in rows.items():
            c = self.clients[rid]
            if advanced is not None:
                c.computed += advanced[row]
            if c.reason and not any(rid in m.values() for m in self.rows.values()):
                ready.add(rid)
        assert set(self.table.retire(e, ran=advanced is not None, advanced=advanced)) == ready

    @rule(rid=st.integers(1, 3))
    def cancel(self, rid: int) -> None:
        event = self.table.cancel(rid, "id")
        if rid in self.clients and not self.clients[rid].reason:
            self.clients[rid].reason = "abort"
            assert event.finished == {rid: "abort"} and unpack(event) == {rid: []}
        else:
            assert not event.finished and not unpack(event)

    @rule(rid=st.integers(1, 3))
    def reap(self, rid: int) -> None:
        if rid not in self.clients:
            return
        c = self.clients[rid]
        if c.reason:
            with pytest.raises(ValueError, match="finished"):
                self.table.start_step(self.epoch + 1, {0: rid})
        if c.reason and all(rid not in m.values() for m in self.rows.values()):
            assert self.table.reap(rid).output_ids == self.clients.pop(rid).output
        else:
            with pytest.raises(ValueError, match="in flight"):
                self.table.reap(rid)

    @invariant()
    def correspondence(self) -> None:
        assert self.clients.keys() == self.table.requests.keys()
        assert self.rows == {e: step.rows for e, step in self.table.steps.items()}
        for rid, c in self.clients.items():
            r = self.table.requests[rid]
            assert r.pending == {e for e, m in self.rows.items() if rid in m.values()}
            assert (r.output_ids, r.computed, r.finished_reason) == (c.output, c.computed, c.reason)
            assert r.reclaimable == (bool(c.reason) and not r.pending)
            assert (r.status == "finished") == bool(c.reason)


TestLifecycle = Lifecycle.TestCase
TestLifecycle.settings = settings(max_examples=100, stateful_step_count=45, deadline=None, derandomize=True)
