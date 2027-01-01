"""Regressions for two coordinator bugs: fragmented role batches and a killing observer.

Both run on a stub supervisor and the real sqlite event log (no transport): the first drives
``_execute`` directly with a load-time rendezvous, the second drives the single change worker
through ``submit``. On the unfixed code the first deadlocks (a role's ranks land in separate
batches) and the second hangs on the change after a raising ``on_result`` observer.
"""

from __future__ import annotations

import asyncio, time
from collections.abc import Awaitable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import msgspec, pytest
from core.change.blobs import BlobStore
from core.change.coordinator import RENDEZVOUS_GEN_ENV, Coordinator, PlanInput, _Run
from core.change.eventlog import EventLog
from core.change.protocol import Abort, Commit, Resume, Resumed
from core.change.state import IdentityManifest
from core.change.types import ActionPlan, ChangeSet, ProcActions, StateRequest, UnitAction
from core.common.ids import HostId, Identity, ProcId
from core.common.result import Ok, Result, diag, fail
from core.supervisor.protocol import (CheckIn, Materialize, Materialized, ProcSpec, ProcStatusReport, Spawn, Spawned,
                                      Status, Stop, Stopped, UnitBrief)
from core.supervisor.supervisor import Loss, ProcStatus, Supervisor, SupervisorTunables, _Host
from core.supervisor.topology import HostSpec, Mesh, RankPlacement, RoleSpec, Topology
from platforms.base import PlatformInfo
from tests.framework.change.harness import Harness, harness as harness
from tests.framework.support import spec
from unit.runtime.types import InstanceState, ProcessPlan, ReloadPlan

OLD, NEW, NEW2 = Identity("old"), Identity("new"), Identity("new2")


class _EmptyPlanner:
    async def plan(self, inp: PlanInput) -> Result[ActionPlan]:
        return Ok(ActionPlan())


class _StubSup:
    """``relaunch``/``launch`` block until every process of the same role has arrived, the way
    ranks that compute together rendezvous while they load. A role split across batches never
    fills its rendezvous."""

    def __init__(self, blobs: BlobStore, groups: dict[str, int]) -> None:
        self.handlers: dict[type[msgspec.Struct], object] = {}
        self.procs: dict[ProcId, Any] = {}
        self.blobs, self.tun, self.groups = blobs, SupervisorTunables(), groups
        self.topology: Topology | None = None
        self.arrived: dict[str, int] = {}
        self.ready: dict[str, asyncio.Event] = {}
        self.batches: list[list[ProcId]] = []
        self.current: list[ProcId] = []
        self.stopped: list[ProcId] = []
        self.launched: list[ProcId] = []
        self.launch_envs: dict[ProcId, dict[str, str] | None] = {}
        self.events: list[tuple[str, ProcId]] = []

    def status(self) -> list[ProcStatus]: return []

    async def stop_for_relaunch(self, proc: ProcId) -> Result[None]:
        self.stopped.append(proc)
        self.events.append(("stop", proc))
        return Ok(None)

    async def launch(self, plan: ProcessPlan, identity: Identity, topo: Topology, *,
                     start_paused: bool = False, env: dict[str, str] | None = None) -> Result[None]:
        self.launched.append(plan.proc)
        self.launch_envs[plan.proc] = dict(env) if env is not None else None
        self.events.append(("launch", plan.proc))
        return await self._rendezvous(plan.proc)

    async def _rendezvous(self, proc: ProcId) -> Result[None]:
        self.current.append(proc)
        role = proc.role
        self.arrived[role] = self.arrived.get(role, 0) + 1
        ready = self.ready.setdefault(role, asyncio.Event())
        if self.arrived[role] >= self.groups[role]:
            ready.set()
        await ready.wait()
        return Ok(None)


def _topo() -> Topology:
    return Topology(hosts=[], mesh=Mesh({}), placement=[], roles=[])


@pytest.mark.covers(edges=("ctrl",), ladder=(5,), kinds=("framework",))
@pytest.mark.parametrize("mode", ["restart", "spawn", "grow"])
def test_role_batches_start_together_even_when_the_plan_interleaves_roles(tmp_path: Path, mode: str) -> None:
    async def main() -> None:
        blobs, sup = BlobStore(tmp_path / "blobs"), _StubSup(BlobStore(tmp_path / "blobs"), {"train": 2, "infer": 1})
        sup.topology = _topo()
        coord = Coordinator(cast(Supervisor, sup), EventLog(tmp_path / "events.sqlite", blobs), planner=_EmptyPlanner())
        train0, infer0, train1 = ProcId(HostId("host-a"), "train", 0), ProcId(HostId("host-b"), "infer", 0), ProcId(HostId("host-c"), "train", 1)
        order, topo = [train0, infer0, train1], sup.topology
        assert topo is not None
        plan = (ActionPlan(procs=[ProcActions(p, restart=ProcessPlan(p, OLD, [])) for p in order], topology=topo) if mode == "restart"
                else ActionPlan(spawn=[ProcessPlan(p, OLD, []) for p in order], topology=topo) if mode == "spawn"
                else ActionPlan(procs=[ProcActions(p, restart=ProcessPlan(p, OLD, [])) for p in (train0, infer0)], spawn=[ProcessPlan(train1, OLD, [])], topology=topo))
        run, original = _Run(1, ChangeSet(base=OLD), plan, OLD, old_topology=topo), Coordinator._started
        async def recording(starts: Iterable[Awaitable[Result[None]]]) -> None:
            sup.current = []
            sup.batches.append(sup.current)
            await original(starts)
        setattr(coord, "_started", recording)
        await asyncio.wait_for(coord._execute(run, IdentityManifest()), timeout=3.0)
        assert all(len({p.role for p in b}) == 1 for b in sup.batches) and [infer0] in sup.batches and set(sup.launched) == set(order) and set(next(b for b in sup.batches if train0 in b)) == {train0, train1}
        assert set(run.restarted) == (set() if mode == "spawn" else ({train0, infer0} if mode == "grow" else set(order))) and set(run.spawned) == (set() if mode == "restart" else ({train1} if mode == "grow" else set(order)))
        for rname in ("infer", "train"):
            stops, launches = [i for i, (ev, p) in enumerate(sup.events) if ev == "stop" and p.role == rname], [i for i, (ev, p) in enumerate(sup.events) if ev == "launch" and p.role == rname]
            assert not stops or max(stops) < min(launches)
        e0, e1, ei, peer = sup.launch_envs[train0], sup.launch_envs[train1], sup.launch_envs[infer0], ProcId(HostId("host-a"), "train", 1)
        assert e0 is not None and e0 == e1 and RENDEZVOUS_GEN_ENV in e0 and ei is not None and ei != e0
        for p, g, gpu in ((train0, "a-1", "0"), (peer, "a-2", "1")):
            sup.procs[p] = SimpleNamespace(spec=ProcSpec(p, OLD, ProcessPlan(p, OLD, []), "u", "127.0.0.1", env={"CUDA_VISIBLE_DEVICES": gpu, RENDEZVOUS_GEN_ENV: g}, platform="cuda_graph"), checkin=CheckIn(p, 1, OLD, {}, [], [], [], [], device_arch="sm90"), units=[])
        assert coord._build_group_key(train0) == coord._build_group_key(peer)
    asyncio.run(main())


@pytest.mark.covers(edges=("ctrl",), kinds=("framework",))
def test_a_raising_observer_does_not_kill_the_change_worker(tmp_path: Path) -> None:
    async def main() -> None:
        blobs = BlobStore(tmp_path / "blobs")
        log = EventLog(tmp_path / "events.sqlite", blobs)
        sup = _StubSup(blobs, groups={})
        coord = Coordinator(cast(Supervisor, sup), log, planner=_EmptyPlanner())
        coord.identity = OLD

        def boom(result: object) -> None:
            raise RuntimeError("observer boom")

        coord.on_result.append(boom)
        await coord.start()
        try:
            # state-only internal changes keep the identity, so each base stays valid.
            def change(under: Identity) -> ChangeSet:
                return ChangeSet(base=OLD, source="internal", computed_under=under, state_only=True)

            r1 = await asyncio.wait_for(coord.submit(change(OLD)), timeout=2.0)
            assert r1.status == "committed", r1.diagnostics
            # a stale internal change is delivered through _finish_dropped, the other call site.
            rd = await asyncio.wait_for(coord.submit(change(Identity("stale"))), timeout=2.0)
            assert rd.status == "dropped", rd.diagnostics
            # On the unfixed code the worker died after r1, so this submit never completes.
            r2 = await asyncio.wait_for(coord.submit(change(OLD)), timeout=2.0)
            assert r2.status == "committed", r2.diagnostics
            assert coord._task is not None and not coord._task.done()
            failures = log.events("observer_failed")
            assert len(failures) == 3
            assert all("observer boom" in d["error"] for _, _, d in failures)
        finally:
            coord.close()
    asyncio.run(main())


def _grouped(h: Harness, mp: pytest.MonkeyPatch, units: list[Any] | None = None) -> tuple[Topology, list[ProcId]]:
    procs, specs, launched, orig = list(h.hosts), [h.unit] if units is None else list(units), [], h.sup.call
    topo = Topology([HostSpec(p.host, "127.0.0.1", "/u") for p in procs], Mesh({"tp": len(procs)}), [RankPlacement(i, p.host, 0) for i, p in enumerate(procs)], [RoleSpec("worker", [h.unit.id], per_rank=True)])
    h.sup.topology, h.coord.manifest = topo, IdentityManifest(topology=topo)
    h.coord.log.record_identity(OLD, h.coord.manifest, None)
    for p in procs:
        h.sup.procs[p].checkin, h.sup.procs[p].spec = CheckIn(p, 0, OLD, {}, [], [], [], []), msgspec.structs.replace(h.sup.procs[p].spec, plan=msgspec.structs.replace(h.sup.procs[p].spec.plan, collective=True))
    h.action_plan = ActionPlan(procs=[ProcActions(p, actions=[UnitAction(h.unit.id, "install")], plan_after=ProcessPlan(p, OLD, [h.unit], collective=True)) for p in procs])
    def call(p: ProcId, m: msgspec.Struct, *, timeout: float | None = None) -> Awaitable[Result[msgspec.Struct]]:
        if launched and isinstance(m, Status):
            return asyncio.sleep(0, Ok(ProcStatusReport(p, h.coord.identity, None, [UnitBrief(s.id, InstanceState.ACTIVE, generation=1) for s in specs], paused=True)))
        return asyncio.sleep(0, Ok(Resumed(getattr(m, "change_id"), h.coord.identity, rolled_back=False))) if launched and type(m).__name__ == "Resume" else orig(p, m, timeout=timeout)
    for attr, fn in (("terminate_all", lambda: asyncio.sleep(0, [])), ("launch", lambda pl, *_a, **_k: asyncio.sleep(0, launched.append(pl.proc) or Ok(None))), ("call", call)):
        mp.setattr(h.sup, attr, fn)
    mp.setattr(h, "plan", lambda inp: asyncio.sleep(0, Ok(ActionPlan(spawn=[ProcessPlan(p, inp.base_identity, list(specs), collective=True) for p in h.hosts], topology=topo)) if inp.cs.source == "startup" else Ok(h.action_plan)))
    return topo, launched


@pytest.mark.covers(edges=("ctrl",), ladder=(2, 5), kinds=("framework",))
@pytest.mark.parametrize("mode", ["spawn_fails", "stop_fails", "commit_collective"])
def test_role_rollback_and_live_collective_commit_sync(harness: Harness, pkg: str, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    h, hid = harness, harness.first.host
    t1 = Topology([HostSpec(hid, "127.0.0.1", "/u")], Mesh({"tp": 1}), [RankPlacement(0, hid, 0)], [RoleSpec("worker", [h.unit.id], per_rank=True)])
    async def main() -> None:
        await h.coord.start()
        h.sup.topology, h.sup.procs[h.first].checkin = t1, CheckIn(h.first, 0 if mode == "commit_collective" else 1, OLD, {}, [], [], [], [])
        if mode == "commit_collective":
            host, lu = h.hosts[h.first], spec(f"{pkg}.loop", f"{pkg}.loop:L", provides=["proc.loop@1"])
            assert host.runtime.code_root is not None
            (Path(host.runtime.code_root) / pkg / "loop.py").write_text('class L:\n    def __init__(self, ctx, cfg): ctx.provide("proc.loop@1", self)\n    def step(self): raise RuntimeError("step boom")\n')
            host.runtime.reload(ReloadPlan(units_to_add=[lu])).unwrap()
            host.tun = msgspec.structs.replace(host.tun, idle_poll_s=0.001)
            host.turn()
            h.action_plan = ActionPlan(procs=[ProcActions(h.first, reload=ReloadPlan(), plan_after=ProcessPlan(h.first, NEW, [h.unit, lu], collective=True))])
            assert [d.code for d in host.diagnostics] == ["host.step_failed"] and (await h.coord.submit(ChangeSet(base=OLD, config={"c": 1}))).status == "committed" and host.spec.plan.collective
            with pytest.raises(RuntimeError, match="step boom"):
                host.turn()
            h.action_plan = ActionPlan(procs=[ProcActions(h.first, reload=ReloadPlan(), plan_after=ProcessPlan(h.first, NEW2, [h.unit, lu], collective=False))])
            assert (await h.coord.submit(ChangeSet(base=h.coord.identity, config={"c": 2}))).status == "committed" and not host.spec.plan.collective
            host.turn()
            assert len(host.diagnostics) == 3 and host.diagnostics[-1].code == "host.step_failed"
            return
        w0, w1, spawned, stops = h.first, ProcId(hid, "worker", 1), [], [0]
        t2 = Topology([HostSpec(hid, "127.0.0.1", "/u")], Mesh({"tp": 2}), [RankPlacement(0, hid, 0), RankPlacement(1, hid, 0)], [RoleSpec("worker", [], per_rank=True)])
        h.sup.hosts[hid], h.sup._incarnation[w0], h.sup.procs[w0].spec = _Host(hid, "agent", PlatformInfo("fake"), time.monotonic()), 1, msgspec.structs.replace(h.sup.procs[w0].spec, incarnation=1)
        def call(_a: str, m: msgspec.Struct, *, timeout: float) -> Awaitable[Result[msgspec.Struct]]:
            if isinstance(m, Stop):
                stops[0] += 1
                return asyncio.sleep(0, fail("t", "stop", "timeout", code="ipc.timeout") if mode == "stop_fails" and stops[0] == 1 else Ok(Stopped(m.proc, 0, False)))
            assert isinstance(m, Spawn) and isinstance(h.sup._check_in(CheckIn(m.spec.proc, m.spec.incarnation, m.spec.identity, {}, [UnitBrief("bad", InstanceState.FAILED, "boom")] if mode == "spawn_fails" and m.spec.proc == w1 else [], [], [], [])), Ok)
            spawned.append((m.spec.proc, m.spec.identity))
            return asyncio.sleep(0, Ok(Spawned(m.spec.proc, 100 + m.spec.incarnation)))
        monkeypatch.setattr(h.sup.client, "call", call)
        h.coord.identity_fn, h.action_plan = (lambda _: NEW), ActionPlan(procs=[ProcActions(w0, restart=ProcessPlan(w0, NEW, []))], spawn=[ProcessPlan(w1, NEW, [])], topology=t2)
        r = await h.coord.submit(ChangeSet(base=OLD, topology=t2))
        assert r.status == "aborted" and not h.coord.recovery_required and h.sup.topology == t1 and w1 not in h.sup.procs and h.sup._previous == {} and h.sup.procs[w0].spec.identity == OLD and (all(p != w1 for p, _ in spawned) if mode == "stop_fails" else ((w1, NEW) in spawned and (w0, OLD) in spawned))
    asyncio.run(main())


@pytest.mark.covers(edges=("ctrl", "state"), ladder=(2, 4, 5), kinds=("framework",))
@pytest.mark.parametrize("mode", ["Commit", "Resume", "loss", "cancel", "commit_drop", "clear_on_remove", "relaunch_previous", "restart_stopped", "during_abort", "after_abort", "control_pause", "control_exec"])
def test_grouped_recovery_state_fencing_and_abort_loss(harness: Harness, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    h = harness
    mark_lost = lambda p: (setattr(h.sup.procs[p], "state", "LOST"), h.coord.process_loss(Loss("process_lost", p.host, [p], "exited")))
    async def main() -> None:
        await h.coord.start()
        if mode in ("relaunch_previous", "restart_stopped"):
            h.sup.topology, h.action_plan, stopped, cold = Topology([HostSpec(p.host, "127.0.0.1", "/u") for p in h.hosts], Mesh({"tp": 1}), [RankPlacement(0, h.first.host, 0)], [RoleSpec("worker", [h.unit.id], per_rank=True)]), ActionPlan(procs=[ProcActions(h.first, actions=[UnitAction(h.unit.id, "install")])]), [], []
            for name, fn in (("stop", lambda p, timeout_s=None: asyncio.sleep(0, stopped.append(p) or Ok(None))), ("stop_for_relaunch", lambda *_a, **_k: asyncio.sleep(0, Ok(None))), ("launch", lambda *_a, **_k: asyncio.sleep(0, Ok(None))), ("relaunch_previous", lambda x, **_k: asyncio.sleep(0, cold.append(x) or Ok(None))), ("restart", lambda x, **_k: asyncio.sleep(0, cold.extend(x) or Ok(None)))):
                monkeypatch.setattr(h.sup, name, fn)
            assert (await h.coord.submit(ChangeSet(base=OLD, state=[StateRequest(h.unit.id, "install")], state_only=True))).status == "committed"
            h.action_plan = ActionPlan(procs=[ProcActions(h.first, restart=ProcessPlan(h.first, OLD, [h.unit]))]) if mode == "relaunch_previous" else ActionPlan(procs=[ProcActions(h.target)], stop=[h.first])
            h.coord.faults.add("after_execute")
            r = await h.coord.submit(ChangeSet(base=OLD, config={"env": 1}))
            assert r.status == "failed" and h.coord.recovery_required and r.state_version == 1 and not cold and h.first in stopped and any(d.code == "change.state_lost_on_rebuild" for d in r.diagnostics) and [d.code for d in r.diagnostics].count("change.recovery_required") == 1
            return
        topo, launched = _grouped(h, monkeypatch, units=[] if mode == "clear_on_remove" else None)
        orig, hits, first_done = h.sup.call, [0], asyncio.Event()
        if mode in ("Commit", "Resume", "commit_drop"):
            h.drop_kind, h.drop_count, h.drop_reply = ("Commit" if mode == "commit_drop" else mode), (-1 if mode == "commit_drop" else 1), (mode != "Commit")
            r = await h.coord.submit(ChangeSet(base=OLD, state=[StateRequest(h.unit.id, "install")], state_only=True))
            assert (r.status == "failed" and r.state_version == 0 and h.coord.state_version == 0 and h.coord.fatal.is_set() and not launched and any(d.code == "change.state_lost_on_rebuild" for d in r.diagnostics) and any(d.code == "change.commit_unacknowledged" and d.subject == str(h.target) for d in r.diagnostics) and [d.code for d in r.diagnostics].count("change.recovery_required") == 1) if mode == "commit_drop" else (r.status == "committed" and r.state_version == 1 and not h.coord.recovery_required and h.messages.count((h.target, mode)) == 2)
        elif mode == "clear_on_remove":
            for act, cs in ((ActionPlan(procs=[ProcActions(p, plan_after=ProcessPlan(p, OLD, [h.unit], collective=True)) for p in h.hosts]), ChangeSet(base=OLD, state=[], state_only=True)), (ActionPlan(procs=[ProcActions(p, actions=[UnitAction(h.unit.id, "install")], plan_after=ProcessPlan(p, OLD, [h.unit], collective=True)) for p in h.hosts]), ChangeSet(base=OLD, state=[StateRequest(h.unit.id, "install")], state_only=True)), (ActionPlan(procs=[ProcActions(p, reload=ReloadPlan(units_to_remove=[h.unit.id]), plan_after=ProcessPlan(p, OLD, [], collective=True)) for p in h.hosts]), ChangeSet(base=OLD, config={"drop": 1}))):
                h.action_plan = act
                assert (await h.coord.submit(cs)).status == "committed" and (bool(h.coord._unpersisted) == bool(cs.state))
            h.action_plan = ActionPlan(procs=[ProcActions(p, plan_after=ProcessPlan(p, h.coord.identity, [], collective=True)) for p in h.hosts])
            h.coord.faults.add("after_execute")
            r = await h.coord.submit(ChangeSet(base=h.coord.identity, config={"x": 2}))
            assert r.status == "aborted" and not h.coord.recovery_required and any(d.code == "change.group_restored" for d in r.diagnostics) and set(launched) == set(h.hosts)
        else:
            async def call(p: ProcId, m: msgspec.Struct, *, timeout: float | None = None) -> Result[msgspec.Struct]:
                if mode == "loss" and p == h.target and isinstance(m, Commit):
                    hits[0] += 1
                    mark_lost(p)
                    return fail("t", "rpc", "lost", code="ipc.timeout")
                if mode == "cancel" and p == h.target and type(m).__name__ == "Prepare" and not hits[0]:
                    hits[0] = 1
                    assert (task := asyncio.current_task()) is not None
                    task.cancel()
                    await asyncio.sleep(0)
                if mode == "during_abort" and isinstance(m, Abort) and p == h.target:
                    await first_done.wait()
                    mark_lost(h.first)
                res = fail("t", "abort", "fail", code="ipc.timeout") if mode.startswith("control_") and isinstance(m, Abort) and p == h.target else await orig(p, m, timeout=timeout)
                if isinstance(m, Abort) and p == h.first:
                    first_done.set()
                return res
            monkeypatch.setattr(h.sup, "call", call)
            if mode == "loss":
                h.coord.tun = msgspec.structs.replace(h.coord.tun, commit_attempts=5, commit_retry_interval_s=10.0)
                t0, r = time.monotonic(), await h.coord.submit(ChangeSet(base=OLD, state=[StateRequest(h.unit.id, "install")], state_only=True))
                assert time.monotonic() - t0 < 2.0 and hits[0] == 1 and r.status == "failed" and h.coord.fatal.is_set() and any(d.code == "change.group_lost" for d in r.diagnostics)
            elif mode == "cancel":
                r1 = await asyncio.wait_for(h.coord.submit(ChangeSet(base=OLD, config={"k": 1})), timeout=5.0)
                assert r1.status == "aborted" and any(d.code == "change.call_cancelled" for d in r1.diagnostics) and (await asyncio.wait_for(h.coord.submit(ChangeSet(base=OLD, config={"k": 2})), timeout=5.0)).status == "committed"
            elif mode in ("during_abort", "after_abort"):
                h.action_plan = ActionPlan(procs=[ProcActions(p, plan_after=ProcessPlan(p, OLD, [h.unit], collective=True)) for p in h.hosts], topology=topo)
                if mode == "after_abort":
                    orig_ab = h.coord._abort
                    monkeypatch.setattr(h.sup, "stop", lambda p, timeout_s=None: asyncio.sleep(0, mark_lost(h.first) and Ok(None)))
                    monkeypatch.setattr(h.coord, "_abort", lambda run: (run.spawned.append(ProcId(HostId("x"), "worker", 2)), orig_ab(run))[1])
                h.coord.faults.add("after_pause")
                r = await h.coord.submit(ChangeSet(base=OLD, config={"rev": 2}))
                assert set(launched) == set(h.hosts) and any(d.code == "change.group_lost" for d in r.diagnostics) and not h.coord.recovery_required
            else:
                term_hits = [0]
                monkeypatch.setattr(h.sup, "terminate_all", lambda: asyncio.sleep(0, term_hits.__setitem__(0, term_hits[0] + 1) or []))
                h.coord.local, h.action_plan = cast(Any, SimpleNamespace(prepare=lambda *a: asyncio.sleep(0, Ok(None)), execute=lambda *a: Ok(None), commit=lambda *a: None, abort=lambda *a: [diag("config", "abort", "old cfg failed", code="config.undeclared")])), msgspec.structs.replace(h.action_plan, control=ProcActions(ProcId(HostId("control"), "control", 0)))
                h.coord.faults.add("after_pause" if mode == "control_pause" else "after_execute")
                r = await h.coord.submit(ChangeSet(base=OLD, config={"k": 1}))
                assert r.status == "failed" and h.coord.fatal.is_set() and not launched and term_hits[0] == 1 and any(d.code == "config.undeclared" for d in r.diagnostics) and [d.code for d in r.diagnostics].count("change.recovery_required") == 1
    asyncio.run(main())


@pytest.mark.covers(edges=("ctrl",), ladder=(5,), kinds=("framework",))
def test_apply_topology_ignores_injected_rendezvous_gen_after_coordinator_launch(
    harness: Harness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    h, hid, w0 = harness, harness.first.host, harness.first
    topo_with = lambda val: Topology([HostSpec(hid, "127.0.0.1", "/u")], Mesh({"tp": 1}),
                                     [RankPlacement(0, hid, 0)],
                                     [RoleSpec("worker", [], per_rank=True, env={"USER_VAR": val})])
    t1, plan1 = topo_with("1"), ProcessPlan(w0, NEW, [])

    async def main() -> None:
        await h.coord.start()
        h.sup.forget(h.target)
        h.sup.topology = t1
        h.sup.hosts[hid] = _Host(hid, "agent", PlatformInfo("fake"), time.monotonic())
        h.sup._incarnation[w0] = 1
        h.sup.procs[w0].spec = msgspec.structs.replace(h.sup.procs[w0].spec, incarnation=1)
        orig_call = h.sup.call

        def agent_call(_a: str, m: msgspec.Struct, *, timeout: float) -> Awaitable[Result[msgspec.Struct]]:
            if isinstance(m, Materialize):
                return asyncio.sleep(0, Ok(Materialized(m.identity, "/u", 0, 0)))
            if isinstance(m, Stop):
                return asyncio.sleep(0, Ok(Stopped(m.proc, 0, False)))
            assert isinstance(m, Spawn)
            h.sup._check_in(CheckIn(m.spec.proc, m.spec.incarnation, m.spec.identity, {}, [], [], [], [])).unwrap()
            return asyncio.sleep(0, Ok(Spawned(m.spec.proc, 100 + m.spec.incarnation)))

        def proc_call(p: ProcId, m: msgspec.Struct, *, timeout: float | None = None) -> Awaitable[Result[msgspec.Struct]]:
            if p == w0 and isinstance(m, Resume):
                return asyncio.sleep(0, Ok(Resumed(m.change_id, m.identity)))
            return orig_call(p, m, timeout=timeout)

        monkeypatch.setattr(h.sup.client, "call", agent_call)
        monkeypatch.setattr(h.sup, "call", proc_call)
        h.coord.identity_fn = lambda _: NEW
        h.action_plan = ActionPlan(procs=[ProcActions(w0, restart=plan1)], topology=t1)
        res = await h.coord.submit(ChangeSet(base=OLD, topology=t1))
        assert res.status == "committed", res.diagnostics
        assert RENDEZVOUS_GEN_ENV in h.sup.procs[w0].spec.env and h.sup.procs[w0].spec.env["USER_VAR"] == "1"
        pid = h.sup.local_pid(w0)
        assert pid is not None
        same = (await h.sup.apply_topology(t1, NEW, {}, lambda _: plan1)).unwrap()
        assert same.keep == [w0] and not same.restart and not same.start and not same.stop
        assert h.sup.local_pid(w0) == pid
        changed = (await h.sup.apply_topology(topo_with("2"), NEW, {}, lambda _: plan1)).unwrap()
        assert changed.restart == [w0] and not changed.keep
        assert h.sup.local_pid(w0) != pid and h.sup.procs[w0].spec.env["USER_VAR"] == "2"

    asyncio.run(main())
