"""Generation fences at drain, abort, commit and scheduler fault boundaries."""
from __future__ import annotations

import pytest

from core.contracts.records import Capacity, Resync, StepFailure
from core.sched.drain import Drain
from core.state.alloc.unit import JointLedger
from core.state.alloc.radix import RadixLedger
from tests.framework.formal.plane import KV, PAGE, SLOT, TRACK, Plane, request, samples, seed
from tests.framework.formal.replay import controls, trace


class Transfers(JointLedger):
    busy = False

    @property
    def pending(self) -> bool:
        return self.busy


@pytest.mark.parametrize("case", controls("CapacityGate"))
def test_transfer_barrier_trace(case: str) -> None:
    states = trace("CapacityGate", case)
    ledger = Transfers([PAGE, TRACK])
    p = Plane(tp=2, ledgers=[ledger])
    small = Capacity({KV: 1, SLOT: 8}, p.ident)
    p.answer(0, 0, small)
    assert not ledger.fits(3)
    d = Drain(p.loop)
    ledger.busy = states[0]["cache"]
    diverged = False
    for s in states[1:]:
        op = s["op"]
        if op == "Drain":
            d.start_drain({"mode": s["mode"], "gate": s["gate"]})
            diverged = d.drained() != (s["phase"] == "Paused")
        elif op == "Cache":
            ledger.busy = False
        elif op == "Ack":
            assert d.drained()
        elif op == "Abort":
            d.abort()
        elif op == "Commit":
            d.commit()
            p.ident = "v2"
        elif op == "Old":
            p.answer(0, 0, small)
        elif op == "Malformed":
            p.answer(1, 0, Capacity({KV: 1}, p.ident))
        elif op in ("A", "B"):
            p.answer(int(op == "B"), 0, Capacity(p.items, p.ident))
        elif op == "Enqueue":
            p.submit(request(limit=1))
            diverged = bool(p.events()) != s["rejected"]
        else:
            assert op == "Plan"
            diverged = not p.loop._plan()
        actual = (p.loop.held, p.loop.capacity_wanted, set(p.loop.capacity),
                  p.loop.capacity.get(0) == small.items, ledger.fits(3))
        expected = (s["held"], set(s["wanted"]), set(s["reports"]), s["small"], s["installed"])
        if diverged or actual != expected:
            diverged = True
            break
        if p.loop.capacity_wanted:
            assert not p.loop._plan()
    assert diverged == case.startswith("mutant-")


@pytest.mark.parametrize("case", controls("Rebase"))
def test_rebase_trace(case: str) -> None:
    states = trace("Rebase", case)
    p = Plane(cached=True, batch=1)
    ledger = p.ledgers[0]
    assert isinstance(ledger, RadixLedger)
    if not states[0]["room"]:
        p.answer(0, 0, Capacity({KV: 2, SLOT: 8}, p.ident))
    seed(ledger, [1, 2])
    p.submit(request(prompt=[1, 2, 3], limit=1))
    entry = p.table.requests[1]
    assert p.loop._plan() and entry.computed == 2
    drain = Drain(p.loop)
    visible = False
    diverged = False
    for s in states[1:]:
        op = s["op"]
        if op == "Move":
            p.plans[0].generation += 1
            p.loop._flush()
            plan, delta, ops = p.read_plan(0, 1)
            assert delta.full and list(plan.positions.values()) == [2] and ops.copy
            p.results[0].generation += 1
            assert (entry.computed == 0) == s["rebased"]
        elif op in ("Sampled", "Resync", "Fail"):
            p.answer(0, 1, samples() if op == "Sampled" else Resync() if op == "Resync" else StepFailure("lost"))
        elif op == "Adopt":
            drain.start_drain({"mode": "refuse", "gate": True})
            assert drain.drained()
            drain.commit()
            p.ident = "v2"
            p.loop.step()
            assert not p.table.steps and not ledger.stale
        else:
            assert op == "Retry" and p.plan() == 2
            plan, delta, ops = p.read_plan(0, 2)
            assert delta.full and list(plan.positions.values()) == [0] and not ops.copy
            p.answer(0, 2, samples(tokens=[8]))
        visible |= any(len(event.tokens) for event in p.events())
        actual = (bool(p.loop.flights), bool(p.loop.fault), bool(p.loop.occupancy()[2]),
                  entry.finished_reason == "abort", visible, p.loop.full)
        expected = tuple(s[k] for k in ("flight", "fault", "blocked", "cancelled", "visible", "full"))
        if actual != expected:
            diverged = True
            break
        p.check()
    if case == "mutant-SkipRetry":
        assert not diverged and p.plan() == 2 and p.read_plan(0, 2)[1].full
    else:
        assert diverged == case.startswith("mutant-")


def test_commit_forgets_prior_rank_reports() -> None:
    p = Plane(tp=2)
    d = Drain(p.loop)
    d.start_drain({"mode": "wait"})
    d.commit()
    p.ident = "v2"
    p.answer(0, 0, Capacity({KV: 2, SLOT: 8}, p.ident))
    # A rank reporting early must not install a mixed-generation minimum.
    assert p.ledgers[0].fits(8) and p.loop.capacity_wanted == {1}
    p.answer(1, 0, Capacity(p.items, p.ident))
    assert not p.ledgers[0].fits(8) and not p.loop.capacity_wanted


def test_old_report_cannot_shrink_a_refreshed_domain() -> None:
    p = Plane()
    p.answer(0, 0, Capacity({KV: 1, SLOT: 8}, "old"))
    assert p.ledgers[0].fits(3) and p.loop.capacity[0] == p.items


def test_legacy_capacity_is_only_usable_outside_refresh() -> None:
    p = Plane()
    p.answer(0, 0, Capacity({KV: 1, SLOT: 8}))
    assert not p.ledgers[0].fits(3)
    d = Drain(p.loop)
    d.start_drain({"mode": "wait"})
    d.commit()
    p.ident = "v2"
    p.answer(0, 0, Capacity(p.items))
    assert p.loop.capacity_wanted == {0} and not p.ledgers[0].fits(3)


@pytest.mark.parametrize("case", controls("Recovery"))
def test_fault_trace(case: str) -> None:
    states = trace("Recovery", case)
    p = Plane(tp=2, batch=1)
    loop = p.loop
    p.submit(request())
    for n in (1, 2):
        p.plans[1].blocks = 3 - n <= states[0]["outbox"]
        p.plan()
    p.plans[1].blocks = False
    r = p.table.requests[1]
    d = Drain(loop)
    diverged = False
    reset = False
    for s in states[1:]:
        op = s["op"]
        if op == "Fail":
            p.answer(0, 1, StepFailure("worker"))
            assert p.events()[0].errors.keys() == {1}
        elif op == "Abort":
            d.start_drain({"mode": "wait"})
            d.abort()
        elif op == "Commit":
            d.start_drain({"mode": "refuse"})
            d.commit()
            p.ident = "v2"
        elif op == "Recover":
            loop._recover()
            reset = loop.full
        elif op == "Adopt":
            loop._adopt()
        elif op == "Serve":
            for rank in (0, 1):
                p.plans[rank].records.clear()
                p.answer(rank, 0, Capacity(p.items, p.ident))
            p.submit(request(2))
            assert p.plan() == 3
            for rank in (0, 1):
                assert p.read_plan(rank, 3)[1].full
        else:
            assert op == "Late"
            p.answer(1, 1, samples())
            assert not p.events()
        actual = (bool(loop.fault), not r.finished(), sum(len(o.queue) for o in loop.plans),
                  p.table.get(1) is not None, len(r.pending), reset)
        expected = tuple(s[k] for k in ("fault", "client", "outbox", "held", "pending", "full"))
        if actual != expected:
            diverged = True
            break
    if case == "mutant-StayFaulted":
        assert loop.fault and p.ident != loop.fault_identity
        loop.step()
        assert not loop.fault and loop.full and not p.table.steps
    else:
        assert diverged == case.startswith("mutant-")


@pytest.mark.parametrize("cached", [False, True])
def test_growth_cannot_reject_on_previous_capacity(cached: bool) -> None:
    p = Plane(tp=2, cached=cached)
    small = Capacity({KV: 1, SLOT: 8}, p.ident)
    p.answer(0, 0, small)
    d = Drain(p.loop)
    d.start_drain({"mode": "wait", "gate": True})
    d.commit()
    p.ident = "v2"
    p.answer(1, 0, Capacity(p.items, p.ident))
    p.answer(0, 0, small)
    p.submit(request(limit=1))
    assert not p.events() and p.table.get(1) is not None
    assert not p.loop._plan() and p.loop.capacity_wanted == {0}
    p.answer(0, 0, Capacity(p.items, p.ident))
    assert p.plan() == 1
    for rank in (0, 1):
        p.answer(rank, 1, samples())
    assert p.events()[0].finished == {1: "length"}


@pytest.mark.parametrize("cached", [False, True])
def test_invalid_capacity_does_not_authorize_old_store_sizes(cached: bool) -> None:
    p = Plane(tp=2, cached=cached)
    d = Drain(p.loop)
    d.start_drain({"mode": "wait"})
    d.commit()
    p.ident = "v2"
    p.answer(0, 0, Capacity(p.items, p.ident))
    p.answer(1, 0, Capacity({KV: 1}, p.ident))
    p.submit(request(limit=1))
    assert not p.loop._plan() and p.loop.capacity_wanted
    p.answer(1, 0, Capacity(p.items, p.ident))
    assert p.plan() == 1


@pytest.mark.parametrize("failure", ["timeout", "worker", "mismatch", "malformed", "resync"])
@pytest.mark.parametrize("cached", [True, False])
def test_fault_is_visible_until_identity_changes(failure: str, cached: bool) -> None:
    p = Plane(tp=2, cached=cached, batch=1)
    p.submit(request(), request(2))
    p.plan()
    p.plan()
    if failure == "worker":
        p.answer(1, 1, StepFailure("late"))
    elif failure == "timeout":
        p.now += 6
        p.loop.step()
    else:
        p.answer(0, 1, samples())
        p.answer(1, 1, Resync() if failure == "resync" else samples(tokens=[5]) if failure == "mismatch"
                 else samples(rows=[0], counts=[2]))
    assert p.loop.fault and not any(p.loop.occupancy())
    assert not p.loop._plan() and p.loop.quiesce() is None
    assert {rid for e in p.events() for rid in e.errors} == {1, 2}
    d = Drain(p.loop)
    d.start_drain({"mode": "refuse", "gate": True})
    assert d.drained()
    d.abort()
    p.submit(request(3))
    assert p.events()[0].finished == {3: "abort"}
    assert p.loop.fault and set(p.table.steps) == {1, 2}
    d.start_drain({"mode": "refuse", "gate": True})
    d.commit()
    p.ident = "v2"
    assert p.loop.step() == 2
    assert p.loop.fault is None and p.loop.adopted and p.loop.full
    assert not p.table.requests and not p.table.steps and not p.loop.home
    for r in range(2):
        p.answer(r, 1, samples())
        p.answer(r, 0, Capacity(p.items, p.ident))
        p.plans[r].records.clear()
    assert not p.events()
    p.check()
    p.submit(request(4, limit=1))
    assert p.plan() == 3
    for r in range(2):
        _, delta, _ = p.read_plan(r, 3)
        assert delta.full and [row.request for row in delta.added] == [4]
        p.answer(r, 3, samples())
    assert p.events()[0].finished == {4: "length"}
    p.check()
    for ledger in p.ledgers:
        if isinstance(ledger, RadixLedger):
            assert not ledger.stale
