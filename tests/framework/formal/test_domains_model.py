"""Per-domain progress, local wire rows and invalidation of waiting prefix matches."""
from __future__ import annotations

from itertools import product

import pytest

from core.contracts.records import Resync
from core.state.alloc.radix import RadixLedger
from tests.framework.formal.plane import KV, SLOT, Plane, request, samples, seed
from tests.framework.formal.replay import controls, trace


@pytest.mark.parametrize("case", controls("Domains"))
def test_domain_trace(case: str) -> None:
    p = Plane(domains=2, tp=2)
    p.submit(request(), request(2))
    p.plan()
    p.plan()
    diverged = False
    for epoch, s in enumerate(trace("Domains", case)[1:], 1):
        if s["op"] == "Reset":
            if p.loop.flights:
                assert not p.loop._plan()
                diverged = True
                break
            p.plan()
            for rank in range(4):
                for n in (1, 2):
                    p.read_plan(rank, n)
                batch, delta, _ = p.read_plan(rank, 3)
                assert delta.full and len(delta.added) == 1
                assert list(batch.from_previous.values()) == [0]
            continue
        assert s["op"] == "Answer"
        mask = s["first" if epoch == 1 else "second"]
        for rank in (2, 0, 3, 1):
            dom = rank // 2
            p.answer(rank, epoch, samples(tokens=[7 + dom]) if mask & (1 << dom) else Resync())
            if rank != 1:
                assert p.table.last_retired < epoch
        actual = (p.table.requests[1].computed, p.table.requests[2].computed,
                  bool(p.loop.fault), p.loop.full)
        expected = (s["left"], s["right"], s["failed"], s["full"])
        if actual != expected or (epoch == 1 and s["voidCode"] != sum(1 << i for i in p.loop.flights[0].void)):
            diverged = True
            break
        p.check()
    assert diverged == case.startswith("mutant-")


def build_domains(a: int, b: int, draft: bool) -> Plane:
    # Seed the two local batches at the same retired epoch. Negative width means
    # a half-prefilled request; positive widths are sets of ready decode rows.
    p = Plane(domains=2, tp=2, draft=3 if draft else 0, batch=2, cached=True)
    rows = {}
    for d, width in enumerate((a, b)):
        ledger = p.ledgers[d]
        for i in range(abs(width)):
            row = d * 2 + i
            rid = row + 1
            r = p.table.add(request(rid, prompt=[rid] * (4 if width < 0 else 2))).unwrap()
            assert ledger.admit(rid, r.prompt_tokens, 18, 1)
            assert ledger.reserve(rid, 2, 1)
            r.row = row
            if width > 0:
                r.output_ids.append(8)
            rows[row] = rid
        ledger.retire(1)
    p.table.start_step(1, rows, dict.fromkeys(rows, 2))
    p.table.retire(1)
    return p


@pytest.mark.covers(edges=("data", "call"), kinds=("logic",))
@pytest.mark.parametrize("draft", [False, True])
def test_all_bucket_choices(draft: bool) -> None:
    for a, b in product(range(-1, 3), repeat=2):
        if not (a or b):
            continue
        p = build_domains(a, b, draft)
        e = p.plan()
        assert e == 2
        for d, width in enumerate((a, b)):
            primary = p.read_plan(2*d, e)
            assert primary == p.read_plan(2*d+1, e)
            plan, delta, _ = primary
            expected = abs(width)
            assert delta.full and plan.bucket == 0 and len(plan.rows) == expected
            assert plan.draft_tokens == (3 if draft else 0)
            assert list(plan.rows.values()) == list(range(expected))
            assert plan.phase == ("prefill" if width < 0 else "decode")
            ledger = p.ledgers[d]
            assert isinstance(ledger, RadixLedger)
            assert len(ledger.reservations) == expected
            if expected == 0:
                assert all(h.position == 2 for h in ledger.holdings.values())
            for rank in p.loop.domains[d]:
                p.answer(rank, e, samples(list(range(expected)), [7]*expected, [1]*expected))
        assert not p.loop.flights and p.loop.fault is None
        p.check()


@pytest.mark.parametrize("case", controls("Buckets"))
def test_wire_bucket_trace(case: str) -> None:
    s = trace("Buckets", case)[-1]
    p = build_domains(s["a"], s["b"], bool(s["draft"]))
    e = p.plan()
    plans = [p.read_plan(r, e)[0] for r in range(4)]
    assert plans[0] == plans[1] and plans[2] == plans[3]
    actual = (plans[0].bucket, plans[2].bucket, len(plans[0].rows), len(plans[2].rows), len(plans),
              plans[0].draft_tokens, plans[2].draft_tokens)
    expected = (s["u"], s["v"], abs(s["x"]), abs(s["y"]), s["recipients"], s["dx"], s["dy"])
    assert (actual != expected) == case.startswith("mutant-")


def test_reuse_after_domain_admission_cannot_hit_another_prompt() -> None:
    p = Plane(domains=2, cached=True)
    for ledger in p.ledgers:
        assert isinstance(ledger, RadixLedger)
        seed(ledger, [1, 2, 3, 4])
    p.submit(request(prompt=[1, 2, 3, 4, 5], limit=1))
    p.plan()
    assert p.table.requests[1].computed == 4
    p.answer(0, 1, samples())
    p.answer(1, 1, samples([], [], []))
    assert not p.table.requests
    p.submit(request(prompt=[6, 7, 8, 9, 0], limit=1))
    p.plan()
    assert p.table.requests[1].computed == 0
    assert all(isinstance(led, RadixLedger) and 1 not in led.matches for led in p.ledgers)


@pytest.mark.parametrize("case", controls("MatchMemo"))
def test_incremental_cache_trace(case: str) -> None:
    p = Plane(domains=2, cached=True)
    a, b = p.ledgers
    assert isinstance(a, RadixLedger) and isinstance(b, RadixLedger)
    original = list(range(9))
    for led in (a, b):
        seed(led, original[:4])
    diverged = False
    for s in trace("MatchMemo", case)[1:]:
        op = s["op"]
        if op == "Probe":
            prompt = original if s["query"] == 1 else [7] * 9
            actual = (a.match(1, prompt), b.match(1, prompt))
            assert actual == tuple(led.tree.match(prompt[:8]).prefix for led in (a, b))
            if actual != (s["left"]*2, s["right"]*2):
                diverged = True
                break
        elif op == "Insert":
            seed(b, original[:8])
        elif op == "Split":
            for ledger in (a, b):
                ledger.tree.split_at(ledger.tree.root, original, 2)
        elif op == "Evict":
            pages, states = b.tree.evict_pages(8)
            b.free[SLOT].extend(states)
            b.free[KV].extend(pages)
        else:
            assert op == "Reuse"
            # Admission in one domain forgets the other domain's probe via Scheduler._carry_out.
            p.submit(request(prompt=original))
            p.loop.turned_away[1] = 1
            assert p.plan() == 1 and 1 in a.holdings
            p.submit(cancel=[1])
            for rank in (0, 1):
                p.answer(rank, 1, Resync())
            assert not p.table.requests and all(1 not in led.matches for led in (a, b))
    assert diverged == case.startswith("mutant-")
