"""Physical slot contents must agree with every checkpoint advertised by the ledger."""
from __future__ import annotations

import pytest

from core.contracts.state import StateDecl
from core.state.alloc.radix import RadixLedger
from core.state.alloc.unit import Unit
from tests.framework.formal.plane import KV, PAGE, SLOT, SNAPSHOT, TRACK, Context, configuration
from tests.framework.formal.replay import controls, trace


def prefilled(draft: int) -> RadixLedger:
    # A three-token prompt stops one token short of the first tracking boundary.
    cfg = configuration(1, 1, draft, True)
    cfg["alloc.states"] = [PAGE, StateDecl(SLOT, 1, {}, "slot", checkpoint_mode="track", checkpoint_align=4)]
    ctx = Context()
    Unit(ctx, cfg)
    led = ctx.use("ledger@1")
    assert isinstance(led, RadixLedger) and led.decode_grid == 4
    led.set_capacity({KV: 12, SLOT: 10})
    prompt = [0, 1, 2]
    assert led.admit(1, prompt, 20, 1)
    assert led.reserve(1, 3, 1)
    led.retire(1)
    led.commit(1, prompt)
    return led


@pytest.mark.parametrize("case", controls("Tracking"))
def test_tracking_trace(case: str) -> None:
    states = trace("Tracking", case)
    draft = states[0]["d"]
    led = prefilled(draft)
    h = led.holdings[1]
    writes, queue = {}, []
    diverged = False
    for s in states[1:]:
        if s["op"] == "Reserve":
            e = s["sent"] + 1
            given = led.reserve(1, h.committed + draft * (len(queue)+1), e, speculative=True)
            assert given and set(given.track) == {SLOT}
            dst, grid = given.track[SLOT]
            assert grid == -4
            target = h.track.index(dst)
            queue.append((e, target))
        else:
            assert s["op"] == "Retire"
            e, target = queue.pop(0)
            pos = h.committed + s["n"]
            for i in range(h.committed + 1, pos+1):
                if i % 4 == 0:
                    writes[target] = i
            led.retire(e, advanced={1: s["n"]})
            assert h.committed == pos
        if h.last_seqlen:
            assert writes[h.last_idx] == h.last_seqlen
        if h.prev_seqlen:
            assert writes[1-h.last_idx] == h.prev_seqlen
        actual = (target, h.committed, h.next_idx, h.last_idx, h.last_seqlen or 0, h.prev_seqlen or 0)
        if actual != tuple(s[k] for k in ("target", "pos", "nxt", "idx", "last", "prev")):
            diverged = True
            break
    assert diverged == case.startswith("mutant-")


def test_two_adjacent_verifications_cross_two_boundaries() -> None:
    led = prefilled(3)
    first = led.reserve(1, 6, 2, speculative=True)
    second = led.reserve(1, 9, 3, speculative=True)
    assert first and second
    led.retire(2, advanced={1: 2})  # 3 -> 5 stores checkpoint 4
    led.retire(3, advanced={1: 3})  # 5 -> 8 stores checkpoint 8
    # The client stopped before the second result. Only checkpoint 4 is usable.
    led.release(1, 3, range(5))
    hit = led.tree.match(range(4))
    a, b = first.track[SLOT][0], second.track[SLOT][0]
    assert a != b and hit.prefix == 4 and hit.node.state == a
    assert not led.check()


def test_non_crossing_step_does_not_invent_a_previous_checkpoint() -> None:
    led = prefilled(3)
    for e in (2, 3):
        assert led.reserve(1, 3 + (e-1)*3, e, speculative=True)
    led.retire(2, advanced={1: 1})
    assert led.reserve(1, 10, 4, speculative=True)
    led.retire(3, advanced={1: 1})
    led.retire(4, advanced={1: 3})
    h = led.holdings[1]
    assert h.last_seqlen == 8
    # A missed crossing leaves the other physical slot unwritten.
    assert h.prev_seqlen is None and h.last_idx == 0


@pytest.mark.parametrize("decl", [TRACK, SNAPSHOT], ids=["track", "snapshot"])
@pytest.mark.parametrize("speculative", [False, True])
def test_inflight_decode_keeps_its_own_slot(decl: StateDecl, speculative: bool) -> None:
    led = RadixLedger([PAGE, decl], track_interval=4)
    led.set_capacity({KV: 12, decl.kind: 10})
    prompt = list(range(7))
    assert led.admit(1, prompt, 15, 1)
    first = led.reserve(1, 7, 1)
    second = led.reserve(1, 10 if speculative else 8, 2, speculative)
    assert first and second
    dst = second.snapshot[0][2] if second.snapshot else second.track[decl.kind][0]
    led.retire(1)
    led.commit(1, prompt)
    assert dst in led.holdings[1].track and dst not in led.tree.held()[1]
    led.retire(2, advanced={1: 1} if speculative else None)
    led.release(1, 2, range(8))
    assert led.tree.match(range(8)).node.state == dst
    assert not led.check()
