"""Reference ownership independent of the pool's high-water mark."""
from __future__ import annotations

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule
import pytest

from core.state.alloc.unit import JointLedger
from core.state.alloc.pool import Pool
from tests.framework.formal.plane import KV, PAGE, SLOT, TRACK, SNAPSHOT
from tests.framework.formal.replay import controls, trace


@pytest.mark.parametrize("case", controls("Pool"))
def test_pool_trace(case: str) -> None:
    pool = Pool([PAGE])
    pool.set_capacity(1)
    assert pool.admit(1, [], 0, 2, 3)
    pool.snapshot(1, 1, 3)
    pool.snapshot(1, 2, 5)
    diverged = False
    for s in trace("Pool", case)[1:]:
        op = s["op"]
        if op == "Release":
            pool.release(1, 5)
        elif op in ("Earlier", "Later"):
            pool.retire(3 if op == "Earlier" else 5, ran=False)
        elif op == "Admit":
            if pool.admit(2, [], 0, 2, 6) is None:
                assert 1 in pool.holdings
                diverged = True
                break
        else:
            assert op == "Cancel"
            pool.cancel(2, 6)
        assert not pool.check()
        assert not pool._by_step or not pool.free
        if (bool(pool.free), 1 in pool.holdings, 2 in pool.holdings) != (s["available"], s["owned"], s["second"]):
            diverged = True
            break
    assert diverged == case.startswith("mutant-")


@pytest.mark.parametrize("late_release", [True, False])
def test_reversed_retirement_keeps_the_earlier_writer(late_release: bool) -> None:
    pool = Pool([PAGE])
    pool.set_capacity(2)
    assert pool.admit(1, [], 0, 4, 3)
    pool.snapshot(1, 2, 3)
    pool.snapshot(1, 4, 5)
    if not late_release:
        pool.release(1, 5)
    pool.retire(5, ran=False)
    if late_release:
        pool.release(1, 5)
    assert 1 in pool.holdings and not pool.free
    assert pool.admit(2, [], 0, 2, 6) is None
    pool.retire(3, ran=False)
    assert not pool.holdings and len(pool.free) == 2
    assert pool.check() == []


class JointMachine(RuleBasedStateMachine):
    """A set model with no allocation order, step index or lazy free stack."""

    def __init__(self) -> None:
        super().__init__()
        self.ledger = JointLedger([PAGE, TRACK, SNAPSHOT])
        self.capacity = {KV: 7, SLOT: 3, SNAPSHOT.kind: 2}
        self.ledger.set_capacity(self.capacity)
        self.extent: dict[int, int] = {}
        self.position: dict[int, int] = {}
        self.reservations: dict[int, tuple[int, int, int]] = {}
        self.finishing: dict[int, int] = {}
        self.epoch = 0

    def fits(self, rid: int, n: int) -> bool:
        return (len(self.extent.keys() | {rid}) <= min(self.capacity[SLOT], self.capacity[SNAPSHOT.kind])
                and sum((v + 1) // 2 for k, v in self.extent.items() if k != rid) + (n + 1) // 2
                <= self.capacity[KV])

    @precondition(lambda self: len(self.reservations) < 2)
    @rule(rid=st.integers(1, 4), n=st.integers(1, 12), cancel=st.booleans())
    def propose(self, rid: int, n: int, cancel: bool) -> None:
        if rid in self.finishing:
            return
        self.epoch += 1
        e = self.epoch
        old, before = self.extent.get(rid, 0), self.position.get(rid, 0)
        upto = n + before
        fits = self.fits(rid, upto)
        if not old:
            assert (self.ledger.admit(rid, [], n, e) is not None) == fits
            if not fits:
                return
        assert (self.ledger.reserve(rid, upto, e) is not None) == fits
        if fits:
            if cancel:
                self.ledger.cancel(rid, e)
            else:
                self.reservations[e] = rid, before, upto
                self.extent[rid] = max(upto, old)
                self.position[rid] = upto

    @precondition(lambda self: bool(self.reservations))
    @rule(late=st.booleans(), ran=st.booleans())
    def retire(self, late: bool, ran: bool) -> None:
        e = (max if late else min)(self.reservations)
        rid, before, _ = self.reservations.pop(e)
        self.ledger.retire(e, ran=ran)
        if not ran:
            self.position[rid] = min(self.position[rid], before)
        self.collect()

    @rule(rid=st.integers(1, 4))
    def finish(self, rid: int) -> None:
        if rid in self.extent and rid not in self.finishing:
            last = max((e for e, r in self.reservations.items() if r[0] == rid), default=-1)
            self.finishing[rid] = last
            self.ledger.release(rid, last)
            self.collect()

    def collect(self) -> None:
        for rid in list(self.finishing):
            if all(e > self.finishing[rid] for e in self.reservations):
                del self.position[rid], self.extent[rid]
                del self.finishing[rid]
        if not self.reservations:
            assert not self.finishing

    @invariant()
    def partition(self) -> None:
        for k, pool in self.ledger.pools.items():
            assert pool.holdings.keys() == self.extent.keys()
            assert pool._by_step.keys() == self.reservations.keys()
            used = []
            for rid, h in pool.holdings.items():
                assert len(h.items) == ((self.extent[rid] + 1) // 2 if k == KV else 1)
                assert h.position == self.position[rid] and not h.tentative
                used.extend(h.items)
            assert sorted([*pool.free.returned, *used]) == list(range(pool.free.fresh, self.capacity[k]))
        assert self.ledger.check() == []

    def teardown(self) -> None:
        while self.reservations:
            self.retire(True, False)
        for rid in list(self.extent):
            self.finish(rid)
        self.partition()
        assert not self.extent


TestJoint = JointMachine.TestCase
TestJoint.settings = settings(max_examples=100, stateful_step_count=45, deadline=None, derandomize=True)
