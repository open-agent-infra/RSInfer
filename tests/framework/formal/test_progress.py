"""Progress against recurring priority traffic and a new idle incarnation."""
from __future__ import annotations

import asyncio
from pathlib import Path
import time

import msgspec
import pytest
from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from core.change.coordinator import _Run
from core.change.protocol import Abort, Pause, Paused, Prepare, Resume
from core.change.queue import ChangeQueue, Queued
from core.change.types import ActionPlan, ChangeMeta, ChangeSet, ProcActions
from core.common.ids import Identity
from core.common.result import Failed, Ok
from core.supervisor.protocol import CheckedIn
from tests.framework.change.engine import ALL, SCHED, W0, engine
from tests.framework.change.harness import OLD, Capture, Harness, harness as harness
from tests.framework.cluster.harness import TOY
from tests.framework.formal.replay import trace
from unit.runtime.host import LOOP_SERVICE, ProcessHost

OTHER = Identity("other")


class QueueModel(RuleBasedStateMachine):
    """Reference order is a minimum over all entries, independent of lane deques."""

    def __init__(self) -> None:
        super().__init__()
        self.q = ChangeQueue()
        self.waiting: list[Queued] = []
        self.current = OLD
        self.owed = False

    @rule(fault=st.booleans(), internal=st.booleans())
    def push(self, fault: bool, internal: bool) -> None:
        cs = ChangeSet(OLD, source="internal" if internal else "apply", meta=ChangeMeta(handles_fault=fault),
                       computed_under=self.current if internal else None)
        self.waiting.append(self.q.push(Queued(cs)))

    @rule()
    def commit(self) -> None:
        self.current = OTHER if self.current == OLD else OLD

    @rule()
    def dispatch(self) -> None:
        def priority(q: Queued) -> int:
            if q.cs.meta.handles_fault:
                return 0
            return 1 if (q.cs.source == "internal") != self.owed else 2

        dropped: list[Queued] = []
        expected = None
        while self.waiting:
            item = min(self.waiting, key=priority)
            self.waiting.remove(item)
            if item.cs.computed_under is not None and item.cs.computed_under != self.current:
                dropped.append(item)
                continue
            if not item.cs.meta.handles_fault:
                self.owed = item.cs.source == "internal" and any(
                    i.cs.source == "apply" and not i.cs.meta.handles_fault for i in self.waiting)
            expected = item
            break
        assert self.q.pop(self.current) == (expected, dropped)

    @invariant()
    def conserved(self) -> None:
        assert sorted(self.q.items(), key=lambda i: i.seq) == self.waiting


TestQueue = QueueModel.TestCase
TestQueue.settings = settings(max_examples=80, stateful_step_count=40, deadline=None)


@pytest.mark.parametrize("case", ["witness-NeverInterrupt", "witness-NeverStale", "mutant-ResetCredit",
                                  "mutant-SkipFault", "mutant-RunStale"])
def test_dispatch_trace(case: str) -> None:
    states = trace("Admission", case)
    q = ChangeQueue()
    normal = q.push(Queued(ChangeSet(OLD)))
    q.push(Queued(ChangeSet(OLD, source="internal", computed_under=OLD)))
    diverged = False
    drops = 0
    for s in states[1:]:
        op = s["op"]
        if op in {"Fault", "Internal"}:
            q.push(Queued(ChangeSet(OLD, source="internal", meta=ChangeMeta(handles_fault=op == "Fault"),
                                    computed_under=OLD if s[op.lower()] == "fresh" else OTHER)))
        elif op.startswith("Drop"):
            drops += 1  # Python consumes the stale prefix in the same pop.
        else:
            item, gone = q.pop(OLD)
            assert all(i.cs.computed_under == OTHER for i in gone)
            assert item is None or item.cs.computed_under != OTHER
            if case == "mutant-ResetCredit" and item is normal:
                assert op == "RunInternal"  # the real worker broke the starvation cycle
                return
            expected = {"RunFault": "fault", "RunInternal": "internal", "Apply": "normal"}[op]
            if item is None or item.lane != expected or (case != "mutant-ResetCredit" and len(gone) != drops):
                diverged = True
                break
            drops = 0
    if case == "mutant-ResetCredit":
        pytest.fail("normal work was not served when replaying the starvation cycle")
    elif case.startswith("mutant-"):
        assert diverged
    else:
        assert not diverged
        if drops:
            assert len(q.pop(OLD)[1]) == drops


class IdleLoop:
    completed: int | None = None

    def step(self) -> int | None:
        return self.completed


@pytest.mark.parametrize("case", ["witness-NeverIdlePause", "witness-NeverBusyPause",
                                  "mutant-ForgetEpoch", "mutant-ForgetRestore", "mutant-SkipLag"])
def test_replacement_joins_the_last_retired_epoch(harness: Harness, monkeypatch: pytest.MonkeyPatch,
                                                case: str) -> None:
    h = harness
    leader = h.hosts[h.first]
    leader.epoch = 1
    actions = ProcActions(h.first, leads_epochs=True)
    run = _Run(1, ChangeSet(OLD), ActionPlan(procs=[actions]), OLD, prepared=[actions], restarted=[h.target])
    old = h.hosts[h.target]
    old.shutdown()
    events = trace("EpochPause", case)[1:]
    restore = events[0]["op"] == "Restore"
    spec = msgspec.structs.replace(old.spec, start_paused=not restore, incarnation=2,
                                   start_epoch=leader.epoch if restore else None)
    follower = h.hosts[h.target] = ProcessHost(spec)
    loop = IdleLoop()
    follower.runtime.provide_host(LOOP_SERVICE, loop)
    monkeypatch.setattr(follower.rpc, "defer", Capture)

    async def replay() -> None:
        (await h.call(h.first, Prepare(1, OLD, actions, 60))).unwrap()
        await h.coord._pause(run)
        reply = None
        for s in events:
            op = s["op"]
            if op in {"Resume", "Restore"}:
                if restore:
                    monkeypatch.setattr(follower, "check_in", lambda: Ok(CheckedIn()))
                    follower.start().unwrap()
                else:
                    errors, _ = await h.coord._confirm(run, [h.target], resume=True, deadline=time.monotonic() + 10)
                    assert not errors
                assert not follower.paused
                (await h.call(h.target, Prepare(2, OLD, ProcActions(h.target), 60))).unwrap()
            elif op == "Issue":
                leader.epoch = 2
            elif op == "Start":
                follower.turn()
            elif op == "Retire":
                loop.completed = 2
                follower.turn()
            elif op == "Leader":
                assert leader.epoch == s["leader"]
                msg = Pause(2, leader.epoch)
                reply = follower.handlers[Pause](follower.registry.wrap(msg, h.sup.me), msg)
                assert isinstance(reply, Capture)
            else:
                assert op == "Pause"
                follower.participant.tick()
        assert isinstance(reply, Capture)
        if case == "mutant-SkipLag":
            assert reply.result is None and not follower.paused
            loop.completed = 2
            follower.turn()
            follower.turn()
        assert reply.result is not None and reply.result.unwrap() == Paused(2, leader.epoch)
        assert follower.paused
        # A duplicate initial Resume cannot open the next transaction or regress its epoch.
        assert isinstance(await h.call(h.target, Resume(1, OLD)), Failed) == restore
        assert follower.paused and follower.epoch == leader.epoch
        (await h.call(h.target, Abort(2))).unwrap()

    asyncio.run(replay())


@pytest.mark.covers(edges=("ctrl",), ladder=(5,), kinds=("framework",))
@pytest.mark.parametrize("rollback", [False, True])
def test_idle_restart_then_apply_over_real_rpc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              rollback: bool) -> None:
    """The old processes retire epoch 7. Every replacement stays idle forever."""
    case = "mutant-ForgetRestore" if rollback else "mutant-ForgetEpoch"
    assert [v["op"] for v in trace("EpochPause", case)] == ["Init", "Restore" if rollback else "Resume", "Leader"]
    marker = tmp_path / "idle"
    monkeypatch.setitem(TOY, "toyc/units.py", f'''
import time
from pathlib import Path

class Loop:
    def __init__(self, ctx, config):
        self.epoch = None if Path({str(marker)!r}).exists() else 7
        ctx.provide("proc.loop@1", self)

    def step(self):
        time.sleep(0.005)
        return self.epoch
''')

    async def main() -> None:
        async with engine(tmp_path) as e:
            async def retired() -> None:
                while [(await e.status(p)).epoch for p in ALL] != [7] * len(ALL):
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(retired(), 10)
            marker.touch()
            previous = e.c.sup.procs[W0].spec
            e.planner.script = lambda inp: ActionPlan(procs=[
                ProcActions(p, leads_epochs=p == SCHED, restart=previous.plan if p == W0 else None)
                for p in ALL])
            if rollback:
                e.coord.faults.add("after_execute")
            first = await e.coord.submit(ChangeSet(e.coord.identity, config={"first": 1}))
            assert first.status == ("aborted" if rollback else "committed"), first.diagnostics
            assert e.c.sup.procs[W0].spec.incarnation > previous.incarnation
            assert (await e.status(W0)).epoch == 7
            e.planner.script = lambda inp: ActionPlan(procs=[ProcActions(p, leads_epochs=p == SCHED) for p in ALL])
            second = await e.coord.submit(ChangeSet(e.coord.identity, config={"second": 2}))
            assert second.status == "committed", second.diagnostics
            assert (await e.status(W0)).epoch == 7

    asyncio.run(main())
