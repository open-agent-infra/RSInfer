"""Rank loss, FIFO completion, worker refusal and identity changes on real wire records."""
from __future__ import annotations

import pytest

from core.contracts.records import Capacity, Resync
from tests.framework.formal.plane import Plane, request, samples
from tests.framework.formal.replay import controls, trace


@pytest.mark.parametrize("case", controls("Flights"))
def test_crash_trace(case: str) -> None:
    p = Plane(tp=2, batch=1)
    p.submit(request())
    p.plan()
    p.plan()
    loop = p.loop
    diverged = False
    # Keep delivery separate from the FIFO retirement loop, just as in _collect.
    for s in trace("Flights", case)[1:]:
        op = s["op"]
        if op in ("A", "B"):
            rank = int(op == "B")
            p.answer(rank, s[op.lower()], samples(), collect=False)
            loop._take_result(rank, p.results[rank].records.popleft())
        elif op == "Results" or (op == "Pair" and loop.expect_results[0]):
            p.results[0].generation = 2
            p.answer(0, 0, Capacity(p.items, p.ident), collect=False)
            loop._take_result(0, p.results[0].records.popleft())
        elif op in ("Plans", "Pair"):
            p.plans[0].generation = 2
            loop._flush()
        elif op == "Retire":
            assert set(loop.flights[0].answers) == {0, 1}
            loop._retire(loop.flights.popleft())
        else:
            assert op == "New" and not loop.flights and loop.full
            p.submit(request(2))
            p.plan()
        p.check()
        move_count = sum("new connection" in msg or "new producer" in msg for msg in loop.diagnostics)
        old = p.table.get(1)
        # "held" describes old request resources, not the next generation of the row.
        actual = (loop.plan_gens[0], loop.result_gens[0], move_count, old is not None,
                  old is None or old.finished(), loop.home.get(2, loop.home.get(1, {})).get(0, 0))
        expected = tuple(s[k] for k in ("planGen", "resultGen", "moves", "held", "lost", "home"))
        if actual != expected or max(p.table.last_retired, 0) != s["front"]:
            diverged = True
            break
    if case == "mutant-StrandRank":
        loop._retire_ready()
        assert not loop.flights and not p.table.requests
    else:
        assert diverged == case.startswith("mutant-")


@pytest.mark.covers(edges=("data", "state"), kinds=("logic", "state"))
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("head_answered", [True, False])
def test_lost_rank_cannot_retire_past_survivor(cached: bool, head_answered: bool) -> None:
    p = Plane(tp=2, cached=cached, batch=1)
    p.submit(request())
    p.plan()
    p.plan()
    if head_answered:
        p.answer(0, 1, samples())
    p.results[0].generation += 1
    p.answer(0, 0, Capacity(p.items, p.ident))
    assert p.table.last_retired == -1
    entry = p.table.requests[1]
    assert entry.finished_reason == "abort" and entry.pending == {1, 2}
    p.check()
    p.answer(1, 1, samples())
    assert p.table.last_retired == 1 and entry.pending == {2}
    p.check()
    p.answer(1, 2, samples())
    assert p.table.last_retired == 2 and not p.table.requests
    assert p.loop.fault is None and p.loop.full
    assert [event.finished for event in p.events()] == [{1: "abort"}]
    p.check()
    p.submit(request(2, limit=1))
    assert p.plan() == 3
    assert p.loop.home == {2: {0: 2, 1: 1}}
    for r in (0, 1):
        p.answer(r, 3, samples())
    assert p.events()[0].finished == {2: "length"} and not p.table.requests
    p.check()


def test_no_result_on_void_domain() -> None:
    p = Plane(domains=2)
    p.submit(request(), request(2))
    p.plan()
    p.plan()
    p.answer(0, 1, Resync())
    p.answer(1, 1, samples())
    assert p.loop.flights[0].void == {0}
    assert not p.loop._plan()
    p.answer(1, 2, samples())
    p.answer(0, 2, samples())
    assert p.loop.fault and p.table.last_retired == 1
    assert p.table.requests[1].computed == 0
    assert p.table.requests[2].computed == 2


@pytest.mark.parametrize("cached", [True, False])
def test_new_generation_can_follow_a_buffered_reply_in_one_poll(cached: bool) -> None:
    p = Plane(cached=cached)
    p.submit(request())
    p.plan()
    p.plan()
    p.answer(0, 1, samples(), collect=False)
    p.loop._take_result(0, p.results[0].records.popleft())
    p.results[0].generation += 1
    p.answer(0, 0, Capacity(p.items, p.ident), collect=False)
    p.loop._take_result(0, p.results[0].records.popleft())
    p.check()
    assert p.table.last_retired == -1
    p.loop._collect()
    assert not p.table.requests and p.table.last_retired == 2
    assert p.loop.fault is None and p.loop.full
    p.check()
