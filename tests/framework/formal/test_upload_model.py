"""Independent host and consumer fences on the persistent batch upload ring."""
from __future__ import annotations

from typing import Any

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
import pytest
import torch

from platforms.torch_eager import TorchEagerPlatform
from tests.framework.formal.replay import controls, trace
from worker.batch.unit import PersistentBatch, _BatchUploadRing

CPU = torch.device("cpu")


class Event:
    def __init__(self) -> None:
        self.busy = False
        self.fail = ""
        self.records = self.waits = 0

    def record(self, stream: Any = None) -> None:
        assert not self.busy, "overwritten while a previous user held the slot"
        self.busy = True
        self.records += 1
        if self.fail == "record":
            raise RuntimeError("record")

    def query(self) -> bool:
        if self.fail == "query":
            raise RuntimeError("query")
        return not self.busy

    def synchronize(self) -> None:
        assert self.busy
        if self.fail == "sync":
            raise RuntimeError("sync")
        self.waits += 1
        self.busy = False


def make() -> PersistentBatch:
    b = PersistentBatch(TorchEagerPlatform(), 2, 16, 4)
    b._copy_event_factory = b._consume_event_factory = Event
    b.set_fast_assign_ring(True)
    return b


def put(ring: _BatchUploadRing, token: int) -> int:
    data, slot = ring.upload_i64_1d([token])
    assert data.tolist() == [token]
    ring.begin_consume(slot)
    ring.record_consumed(slot)
    return slot


def idle(ring: _BatchUploadRing) -> bool:
    return not any(ev.busy for ev in ring.copied + ring.consumed)


class UploadMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.m = make()
        self.unit = _BatchUploadRing.MIN_SLOT_I64 * 8
        self.m.max_retired_bytes = self.unit * _BatchUploadRing.SLOTS
        self.history: list[_BatchUploadRing] = []

    @rule(size=st.sampled_from([1, 2, 3]), count=st.integers(1, 6))
    def upload(self, size: int, count: int) -> None:
        ring = self.m._ring_for(CPU, self.unit*size)
        if ring not in self.history:
            self.history.append(ring)
        for _ in range(count):
            expected = ring.cursor % ring.SLOTS
            assert put(ring, ring.cursor+1) == expected
        assert not idle(ring)

    @rule(index=st.integers(0, 100), host=st.booleans())
    def progress(self, index: int, host: bool) -> None:
        for ring in self.history:
            (ring.copied if host else ring.consumed)[index % ring.SLOTS].busy = False

    @rule()
    def drain(self) -> None:
        self.m.drain_uploads()
        assert all(map(idle, self.history))

    @invariant()
    def accounted(self) -> None:
        active = self.m._upload_rings
        retired = self.m._retired_rings
        assert sum(r.ring_bytes for r in retired) <= self.m.max_retired_bytes
        holders = list(active.values()) + retired
        assert len(holders) == len(set(holders))
        for r in self.history:
            assert r in holders or idle(r)
            assert r.is_idle() == idle(r)
            for c, k in zip(r.copied, r.consumed, strict=True):
                assert c.records == k.records

    def teardown(self) -> None:
        self.drain()
        self.m.free()


TestUpload = UploadMachine.TestCase
TestUpload.settings = settings(max_examples=45, stateful_step_count=24, deadline=None, derandomize=True)


@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("failure", ["record", "query", "sync", "retired"])
def test_unknown_completion_is_quarantined_once(host: bool, failure: str) -> None:
    m = make()
    ring = m._ring_for(CPU, 1)
    fence = (ring.copied if host else ring.consumed)[0]
    if failure == "record":
        fence.fail = failure
        with pytest.raises(RuntimeError, match=failure):
            put(ring, 1)
    else:
        put(ring, 1)
        if failure == "retired":
            m._ring_for(CPU, ring.slot_bytes+1)
            assert ring in m._retired_rings
        fence.fail = failure if failure != "retired" else "query"
        with pytest.raises(RuntimeError, match=fence.fail):
            m.drain_uploads()
    m._quarantine_tainted_rings()
    m._quarantine_tainted_rings()
    assert m._quarantined_rings == [ring]
    assert ring.has_unknown_completion() and not ring.is_idle()
    assert not m.fast_assign_ring
    for action in (m.drain_uploads, lambda: m.set_fast_assign_ring(True), lambda: m._ring_for(CPU, 1)):
        with pytest.raises(RuntimeError, match="quarantin"):
            action()


@pytest.mark.parametrize("case", controls("UploadSlots"))
def test_dual_event_trace_with_retired_buffers(case: str) -> None:
    m = make()
    first = m._ring_for(CPU, 1)
    rings = {1: first}
    diverged = False
    for s in trace("UploadSlots", case)[1:]:
        slot, op = s["slot"], s["op"]
        if op in ("upload", "overwrite"):
            ring = rings[slot]
            # Collapse idle neighbours. Event.record itself rejects a busy target.
            ring.cursor = ring.SLOTS if ring.cursor else 0
            assert put(ring, s["round"]) == 0
            if op == "overwrite":
                assert ring.copied[0].waits + ring.consumed[0].waits > 0
                diverged = True
        elif op == "copied":
            rings[slot].copied[0].busy = False
        elif op == "consumed":
            rings[slot].consumed[0].busy = False
        elif op == "retire":
            rings[2] = m._ring_for(CPU, first.slot_bytes+1)
        elif op == "reap":
            assert m._ring_for(CPU, 1) is rings[2]
        elif op == "poison":
            ring = rings[slot]
            event = ring.copied[0] if ring.copied[0].busy else ring.consumed[0]
            event.fail = "query"
            with pytest.raises(RuntimeError, match="query"):
                ring.is_idle()
            m._quarantine_tainted_rings()
        else:
            assert op == "disable"
            m.set_fast_assign_ring(False)
            assert all(map(idle, rings.values()))
        held = [*m._upload_rings.values(), *m._retired_rings, *m._quarantined_rings]
        actual = ({i for i, r in rings.items() if r.copied[0].busy},
                  {i for i, r in rings.items() if r.consumed[0].busy},
                  {i for i, r in rings.items() if r in m._retired_rings},
                  {i for i, r in rings.items() if r in m._quarantined_rings},
                  {i for i, r in rings.items() if r not in held})
        expected = tuple(set(s[k]) for k in ("host", "device", "retired", "bad", "free"))
        if diverged or actual != expected or m.fast_assign_ring != s["enabled"]:
            diverged = True
            break
    if case == "mutant-StayArmed":
        assert not diverged and m.fast_assign_ring
        m.set_fast_assign_ring(False)
        assert not m.fast_assign_ring and all(map(idle, rings.values()))
    else:
        assert diverged == case.startswith("mutant-")
