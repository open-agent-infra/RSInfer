"""Drive lease time and drain events at real participant safe points, without sleeping."""
from __future__ import annotations

from typing import Any, cast

import msgspec
import pytest

from core.change.protocol import (Abort, Alive, Commit, Decision, Drain, Execute, KeepAlive, Pause, Paused,
                                  Prepare, QueryDecision, Resume)
from core.change.types import ProcActions, UnitAction
from core.common.ids import Identity, InstanceId, UnitId
from core.common.result import Failed, Ok, Result, fail
from core.context.resources import ResourceKind
from core.sched.drain import Drain as SchedulerDrain
from frontend.http.api import Gate
from tests.framework.adversarial.peer import Peer, peer as peer
from tests.framework.change.harness import Capture
from tests.framework.formal.replay import trace
from tests.framework.support import PROC

V1 = Identity("v1")


def test_failed_retirement_fences_resume_and_every_retry(peer: Peer) -> None:
    store = peer.host.runtime.resources
    owner = InstanceId(PROC, peer.unit.id, 1)
    attempted: list[str] = []

    def close(name: str) -> None:
        attempted.append(name)
        if name == "HANDLE":
            raise OSError("deregistration failed")

    releases = []
    for kind in ResourceKind:
        _, release = store.retain(owner, kind.name, 0, lambda: kind.name, close, kind)
        assert release is not None
        releases.append(release)
    peer.send(peer.prepare(1)).unwrap()
    peer.send(Pause(1, None)).unwrap()
    peer.send(Execute(1)).unwrap()
    for drop in releases:
        drop()
    peer.send(Commit(1)).unwrap()
    assert not attempted
    for msg in [Resume(1, V1), Resume(1, V1), Abort(1)]:
        assert isinstance(peer.send(msg), Failed)
        assert peer.host.paused and store.pending == 1
        assert attempted == ["GRAPH", "DESCRIPTOR", "HANDLE"]
        assert peer.state.commits == 1 and peer.state.aborts == 0


@pytest.mark.covers(edges=("ctrl",), kinds=("framework",))
@pytest.mark.parametrize("case", ["witness-NeverQueryCommit", "witness-NeverQueryAbort",
                                  "witness-NeverUnknown", "witness-NeverCrossedAbort", "mutant-PresumeAbort",
                                  "mutant-NoRenew", "mutant-UndoGroup", "mutant-OpenOnQuery"])
def test_lease_trace(peer: Peer, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    states = trace("Lease", case)
    collective = states[0]["collective"]
    request = peer.prepare(1)
    if collective:
        actions = msgspec.structs.replace(request.actions, plan_after=msgspec.structs.replace(
            peer.host.spec.plan, collective=True))
        request = msgspec.structs.replace(request, actions=actions)
    peer.send(request).unwrap()
    p = peer.host.participant
    answer = "unknown"
    decision = "pending"

    def query(address: str, msg: msgspec.Struct, *, timeout: float) -> Result[msgspec.Struct]:
        assert msg == QueryDecision(1)
        if answer == "silent":
            return fail("test", "rpc", "lost")
        if answer == "stale":
            return Ok(Decision(0, "abort"))
        return Ok(Decision(1, cast(Any, answer)))

    monkeypatch.setattr(peer.host.client, "call", query)
    diverged = False
    for state in states[1:]:
        c = p.change
        assert c is not None
        op = state["op"]
        if op == "Execute":
            ready = peer.send(Pause(1, None)).unwrap()
            assert isinstance(ready, Paused)
            peer.send(Execute(1, ready)).unwrap()
        elif op == "Decide":
            decision = state["decision"]
        elif op == "Expire":
            c.deadline = 0
        elif op == "KeepAlive":
            assert isinstance(peer.send(KeepAlive(2)), Failed) and c.deadline == 0
            assert peer.send(KeepAlive(1)).unwrap() == Alive(1)
        else:
            assert op == "Query"
            answer = state["answer"]
            p.tick()
        actual = p.change.phase if p.change else "aborted"
        if peer.state.executes and (decision != "abort" or collective):
            assert peer.host.paused and peer.state.value == 2
            assert peer.host.runtime.resources.pending == 1
        if actual == "committed":
            assert decision == "commit" and peer.state.commits == 1 and peer.host.paused
        if actual == "aborted":
            assert peer.state.value == 1 and peer.state.resources == 0 and not peer.host.paused
        if actual != state["phase"] or (p.change is not None and c.deadline == 0) != state["expired"]:
            diverged = True
            break
    assert diverged == case.startswith("mutant-")


@pytest.mark.parametrize("answer", ["pending", "unknown", "silent", "stale", "abort", "commit"])
def test_expired_executed_lease_requires_a_matching_decision(peer: Peer, monkeypatch: pytest.MonkeyPatch,
                                                          answer: str) -> None:
    peer.send(peer.prepare(1)).unwrap()
    peer.send(Pause(1, None)).unwrap()
    peer.send(Execute(1)).unwrap()
    c = peer.host.participant.change
    assert c is not None
    c.deadline = 0
    reply = (fail("test", "rpc", "lost") if answer == "silent" else
             Ok(Decision(0, "abort") if answer == "stale" else Decision(1, cast(Any, answer))))
    monkeypatch.setattr(peer.host.client, "call", lambda *a, **kw: reply)
    peer.host.participant.tick()
    assert peer.host.paused == (answer != "abort")
    assert peer.state.value == (1 if answer == "abort" else 2)
    assert peer.state.commits == int(answer == "commit")


class Work:
    """Only replace the request counters and in-flight steps observed by the two real gates."""

    gate: str | None = None
    drain_mode: str | None = None
    held = False
    results = (0,)
    killed = False

    def __init__(self, busy: bool, step: bool) -> None:
        self.busy, self.step = busy, step
        self.capacity = {0: {"kv.paged": 8}}

    def open_requests(self) -> int:
        return int(self.busy)

    def occupancy(self) -> tuple[int, int, int]:
        return int(self.busy), 0, int(self.step)

    def cache_pending(self) -> bool:
        return False

    def end_all(self, reason: str) -> int:
        self.killed, self.busy = self.busy, False
        return int(self.killed)

    def flush_ledgers(self) -> None:
        assert not self.held and self.drain_mode is None


@pytest.mark.parametrize("started", [False, True])
def test_pause_cannot_bypass_a_required_drain(peer: Peer, monkeypatch: pytest.MonkeyPatch, started: bool) -> None:
    work = Work(True, False)
    drain = SchedulerDrain(cast(Any, work))
    monkeypatch.setattr(peer.host.runtime, "action_handler", lambda u, a: drain)
    action = UnitAction(peer.unit.id, "drain", {"mode": "wait", "gate": True})
    peer.send(Prepare(1, V1, ProcActions(PROC, drain=[action]), 60)).unwrap()
    msg = Drain(1, 60)
    if started:
        reply = peer.host.handlers[Drain](peer.host.registry.wrap(msg, peer.host.me), msg)
        assert isinstance(reply, Capture) and reply.result is None
    assert isinstance(peer.send(Pause(1, None)), Failed)
    assert isinstance(peer.send(Execute(1)), Failed)
    assert not peer.host.paused and work.busy
    work.busy = False
    if started:
        peer.host.participant.tick()
    peer.send(msg).unwrap()
    assert work.held
    peer.send(Pause(1, None)).unwrap()
    peer.send(Abort(1)).unwrap()
    assert not work.held and work.drain_mode is None


@pytest.mark.covers(edges=("ctrl",), kinds=("logic", "framework"))
@pytest.mark.parametrize("case", ["witness-NeverRefuse", "witness-NeverWait", "witness-NeverForced",
                                  "witness-NeverHeldAbort", "mutant-IgnoreFlight", "mutant-NoGate",
                                  "mutant-KillWait", "mutant-LeakGate"])
def test_drain_trace(peer: Peer, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    states = trace("DrainGate", case)
    start = states[0]
    work = Work(start["busy"], start["step"])
    handlers = {"front": Gate(cast(Any, work)), "sched": SchedulerDrain(cast(Any, work))}
    monkeypatch.setattr(peer.host.runtime, "action_handler", lambda u, a: handlers[u])
    args = {"mode": start["mode"], "gate": start["gate"]}
    drains = [UnitAction(UnitId(n), "drain", args) for n in (["sched"] if start["gate"] else ["front", "sched"])]
    peer.send(Prepare(1, V1, ProcActions(PROC, drain=drains), 60)).unwrap()
    p = peer.host.participant
    diverged = False
    for state in states[1:]:
        op = state["op"]
        if op == "Drain":
            msg = Drain(1, 60)
            reply = peer.host.handlers[Drain](peer.host.registry.wrap(msg, peer.host.me), msg)
            assert isinstance(reply, (Capture, Failed))
        elif op in ("Finish", "Retire", "Timeout"):
            if op == "Timeout":
                assert p.change
                p.change.drain_deadline = 0
            elif op == "Retire":
                work.step = False
            else:
                work.busy = False
            p.tick()
        elif op == "Pause":
            peer.send(Pause(1, None)).unwrap()
            assert peer.host.paused
        elif op == "Commit":
            for message in (Execute(1), Commit(1), Resume(1, V1)):
                peer.send(message).unwrap()
            assert not work.capacity
        elif op == "Abort":
            peer.send(Abort(1)).unwrap()
        else:
            assert op == "Ack"
        if state["phase"] == "drained":
            if not p.change or p.change.phase != "drained" or work.held != state["held"]:
                diverged = True
                break
            assert not any(work.occupancy()) and (work.held or work.gate is not None)
        if state["phase"] == "failed":
            assert p.change and p.change.phase == "prepared"
        assert not work.killed or start["mode"] == "force"
        if state["phase"] == "done":
            assert work.gate is None and not work.held and work.drain_mode is None
        if work.killed != state["killed"] or (work.gate is not None) != state["closed"]:
            diverged = True
            break
    assert diverged == case.startswith("mutant-")
