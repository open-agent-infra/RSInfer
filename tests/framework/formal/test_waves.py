"""Exercise the real planner, wave election, RPC joins and abort fanout."""
from __future__ import annotations

import asyncio
from itertools import product
from pathlib import Path

import msgspec
import pytest

from core.change.coordinator import PlanInput, _Abort, _Run
from core.change.protocol import Abort, Prepare, Prepared, Resume, Resumed
from core.change.state import IdentityManifest
from core.change.types import ActionPlan, ChangeSet, ProcActions
from core.common.framework import FrameworkModules
from core.common.ids import Identity, ProcId, UnitId
from core.common.result import Ok, Result, fail
from core.deps.planner import World, plan
from core.sourcetree import read_tree
from core.supervisor.protocol import CheckIn, ProcIntrospection, ProcSpec, ProcStatusReport, Status, UnitBrief
from core.supervisor.supervisor import _Proc
from core.supervisor.topology import DesiredProc, HostSpec, Mesh, RankPlacement, RoleSpec, Topology, desired_procs
from tests.framework.change.harness import Capture, Harness, OLD, harness as harness
from tests.framework.formal.replay import trace
from tests.framework.support import GENERIC_UNIT, manifest_toml, spec, write_tree
from tests.units.core.test_deps import _hashes, topology
from unit.runtime import InstanceState, ProcessPlan, ReloadPlan
from unit.runtime.host import ProcessHost

NEW = Identity("new")


def test_partial_build_sets_are_only_delegated_when_completely_covered(
    harness: Harness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhaust all 8^3 job sets. Compare builder claims, wire skips and actual local steps."""
    h = harness
    worker = h.hosts[h.first].participant
    jobs = [spec(n, f"{n}.unit:Unit", build=f"{n}.build:make") for n in "abc"]
    procs = desired_procs(topology(3))
    for p, d in procs.items():
        ci = CheckIn(p, 1, OLD, {}, [UnitBrief("boot", InstanceState.ACTIVE)], [], [], [], device_arch="arch")
        ps = ProcSpec(p, OLD, ProcessPlan(p, OLD, []), "", "")
        h.sup.procs[p] = _Proc(d, ps, "RUNNING", checkin=ci, units=ci.units)
    actual: list[tuple[UnitId, str]] = []

    def builds(steps: list[tuple[UnitId, str]], root: str):
        actual.extend(steps)
        return iter(())

    monkeypatch.setattr(worker, "_run_builds", builds)
    for masks in product(range(8), repeat=3):
        assignments = [ProcActions(p, stage=[s for i, s in enumerate(jobs) if mask & (1 << i)])
                       for p, mask in zip(procs, masks, strict=True)]
        first, second = h.coord._plan_prepare_waves(assignments)
        assert len(first) + len(second) == len(procs)
        available: set[tuple[UnitId, str]] = set()
        for actions, skip in first:
            actual.clear()
            worker._builds(actions, "root", skip=skip)
            required = {(u.id, u.manifest.unit.build) for u in actions.stage}
            assert not skip and set(actual) == required and (not required or required - available)
            available.update(actual)
        for actions, skip in second:
            actual.clear()
            worker._builds(actions, "root", skip=skip)
            assert not actual and set(skip) == {s.id for s in actions.stage}
            assert all((s.id, s.manifest.unit.build) in available for s in actions.stage)


@pytest.mark.covers(edges=("ctrl",), ladder=(2,), kinds=("framework",))
@pytest.mark.parametrize("case", ["witness-NeverDelegated", "witness-NeverPartialFirst", "witness-NeverPartialSecond",
                                  "mutant-DoubleBuild", "mutant-CrossTarget", "mutant-EarlyDelegate",
                                  "mutant-UndoVotesOnly"])
def test_build_election_and_partial_failure(harness: Harness, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    h = harness
    states = trace("PrepareWaves", case)
    failure = next((s["peer"] for s in states if s["op"] == "Fail"), 0)
    unit = spec("a", "a.unit:Unit", build="a.build:make")
    procs = desired_procs(topology(3))
    actions = []
    for i, (p, desired) in enumerate(procs.items()):
        ci = CheckIn(p, 1, OLD, {}, [], [], [], [], device_arch="arch2" if i == 2 else "arch1")
        ps = ProcSpec(p, OLD, ProcessPlan(p, OLD, [unit]), "", "", env={"CUDA_VISIBLE_DEVICES": str(i)})
        h.sup.procs[p] = _Proc(desired, ps, "RUNNING", checkin=ci)
        actions.append(ProcActions(p, reload=ReloadPlan(units_to_reload=[unit])))
    cs = ChangeSet(OLD)
    run = _Run(h.coord.log.begin(cs), cs, ActionPlan(procs=actions), NEW)
    builds: set[int] = set()
    votes: set[int] = set()
    skipped: set[int] = set()
    undone: set[int] = set()

    async def call(proc: ProcId, msg: msgspec.Struct, *, timeout: float | None = None) -> Result[msgspec.Struct]:
        who = proc.index + 1
        if isinstance(msg, Abort):
            assert h.coord.log.decision(run.id) == "abort"
            undone.add(who)
            return Ok(Resumed(run.id, OLD, rolled_back=True))
        assert isinstance(msg, Prepare)
        if msg.skip_builds:
            assert votes == {1, 3} and msg.skip_builds == [unit.id]
            skipped.add(who)
        else:
            builds.add(who)
        await asyncio.sleep(0)
        if who == failure:
            return fail("test", "prepare", "lost receipt")
        votes.add(who)
        return Ok(Prepared(msg.change_id))

    async def replay() -> None:
        monkeypatch.setattr(h.sup, "call", call)
        if failure:
            with pytest.raises(_Abort):
                await h.coord._prepare(run, IdentityManifest())
            assert not await h.coord._abort(run)
            assert undone == ({1, 3} if failure != 2 else {1, 2, 3})
            assert not h.coord.recovery_required
        else:
            await h.coord._prepare(run, IdentityManifest())
            assert {a.proc for a in run.prepared} == set(procs)
        assert builds == {1, 3}
        assert skipped == (set() if failure in {1, 3} else {2})

    asyncio.run(replay())


@pytest.mark.covers(edges=("ctrl",), ladder=(5,), kinds=("framework",))
@pytest.mark.parametrize("before,after", [(1, 2), (2, 3), (3, 2), (2, 1)])
def test_mesh_replacement_is_one_fenced_rendezvous(harness: Harness, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch, before: int, after: int) -> None:
    h = harness
    tree = read_tree(write_tree(tmp_path / "engine", {
        "a/unit.toml": manifest_toml("a", "a.unit:Unit", capabilities="collective = true"),
        "a/unit.py": GENERIC_UNIT}))
    src, dst = topology(before), topology(after)
    h.sup.topology = src
    old, new = (IdentityManifest(_hashes(tree.root), topology=t) for t in (src, dst))
    cs = ChangeSet(OLD, topology=dst)
    current = {p: ProcIntrospection(p, OLD, [UnitBrief("a", InstanceState.ACTIVE)]) for p in desired_procs(src)}
    action = plan(World(cs, old, new, tree, tree, current, None, FrameworkModules.default())).unwrap()
    overlap = set(current) & desired_procs(dst).keys()
    assert {a.proc for a in action.procs if a.restart} == overlap
    assert set(action.stop) == set(current) - overlap
    assert {s.proc for s in action.spawn} == set(desired_procs(dst)) - overlap
    run = _Run(1, cs, action, NEW, old_topology=src)
    alive = set(current)
    starts: set[ProcId] = set()
    rendezvous = asyncio.Event()
    for p, d in desired_procs(src).items():
        spec = ProcSpec(p, OLD, ProcessPlan(p, OLD, [], collective=before > 1), "", "")
        h.sup.procs[p] = _Proc(d, spec, "RUNNING")

    async def stop(p: ProcId) -> Result[None]:
        if before > 1 and p.index == 1:
            await asyncio.sleep(0)  # one rank retires more slowly
        alive.discard(p)
        h.sup.procs[p].state = "STOPPED"
        return Ok(None)

    async def launch(s: ProcessPlan, identity: Identity, topo: Topology, *,
                     start_paused: bool, env: dict[str, str] | None = None) -> Result[None]:
        assert start_paused and identity == NEW and topo == dst
        assert not alive, f"new group started before old ranks {alive} were fenced"
        starts.add(s.proc)
        if len(starts) == after:
            rendezvous.set()
        await rendezvous.wait()
        return Ok(None)

    async def main() -> None:
        monkeypatch.setattr(h.sup, "stop", stop)
        monkeypatch.setattr(h.sup, "launch", launch)
        await asyncio.wait_for(h.coord._execute(run, new), 1)
        assert starts == set(desired_procs(dst))
        assert set(run.restarted) == overlap and set(run.spawned) == starts - overlap

    asyncio.run(main())


@pytest.mark.covers(edges=("ctrl",), ladder=(5,), kinds=("framework",))
@pytest.mark.parametrize("decision,bad_status", [("abort", False), ("commit", False), ("commit", True)])
def test_group_rebuild_uses_the_durable_mesh(harness: Harness, monkeypatch: pytest.MonkeyPatch,
                                            decision: str, bad_status: bool) -> None:
    """Shrink 2->1 and abort, or grow 1->2 and lose Resume. Only subprocess I/O is simulated."""
    h = harness
    old, new = (topology(2), topology(1)) if decision == "abort" else (topology(1), topology(2))
    target = OLD if decision == "abort" else NEW
    h.sup.topology = old
    h.sup.procs.clear()
    h.coord.log.record_identity(OLD, IdentityManifest(topology=old), None)
    h.coord.log.record_identity(NEW, IdentityManifest(topology=new), OLD)
    cs = ChangeSet(OLD, topology=new)
    ci = h.coord.log.begin(cs)
    unit = spec("a", "a.unit:Unit", capabilities="collective = true")

    def process(p: ProcId, t: Topology, identity: Identity) -> ProcessPlan:
        return ProcessPlan(p, identity, [unit], collective=t.mesh.size > 1)

    for p, d in desired_procs(old).items():
        ps = ProcSpec(p, OLD, process(p, old, OLD), "", "")
        h.sup.procs[p] = _Proc(d, ps, "RUNNING")
    plan_after = ActionPlan(
        procs=[ProcActions(p, restart=process(p, new, NEW)) for p in desired_procs(new) if p in h.sup.procs],
        stop=[p for p in h.sup.procs if p not in desired_procs(new)],
        spawn=[process(p, new, NEW) for p in desired_procs(new) if p not in h.sup.procs], topology=new)
    run = _Run(ci, cs, plan_after, NEW, old_topology=old)
    checked: set[ProcId] = set()
    opened: set[ProcId] = set()
    recovered: set[ProcId] = set()
    rebuilt = False

    async def cold(inp: PlanInput) -> Result[ActionPlan]:
        nonlocal rebuilt
        assert not h.sup.procs and inp.cs.source == "startup"
        assert inp.new.topology is not None and inp.new.topology.mesh.size == 2
        rebuilt = True
        return Ok(ActionPlan(spawn=[process(p, inp.new.topology, target) for p in desired_procs(inp.new.topology)]))

    async def stop(p: ProcId, timeout_s: float | None = None) -> Result[None]:
        h.sup.procs[p].state = "STOPPED"
        return Ok(None)

    async def spawn(d: DesiredProc, ps: ProcSpec) -> Result[None]:
        assert ps.start_paused, "old ranks must not reopen individually during rollback"
        if rebuilt:
            assert ps.identity == target
            recovered.add(ps.proc)
        h.sup.procs[ps.proc] = _Proc(d, ps, "RUNNING")
        return Ok(None)

    async def call(p: ProcId, msg: msgspec.Struct, *, timeout: float | None = None) -> Result[msgspec.Struct]:
        if not rebuilt:
            assert isinstance(msg, Resume)
            return fail("test", "resume", "lost")
        if isinstance(msg, Status):
            checked.add(p)
            return Ok(ProcStatusReport(p, target, None, [UnitBrief("a", InstanceState.ACTIVE)],
                                       paused=not (bad_status and p.index == 1)))
        assert isinstance(msg, Resume) and msg.identity == target and len(checked) == 2
        opened.add(p)
        return Ok(Resumed(ci, target))

    async def main() -> None:
        monkeypatch.setattr(h, "plan", cold)
        monkeypatch.setattr(h.sup, "call", call)
        monkeypatch.setattr(h.sup, "stop", stop)
        monkeypatch.setattr(h.sup, "spawn", spawn)
        await h.coord._execute(run, IdentityManifest(topology=new))
        if decision == "abort":
            await h.coord._abort(run)
        else:
            status, _ = await h.coord._commit(run)
            assert status == ("failed" if bad_status else "committed")
        assert h.coord.log.decision(ci) == decision
        assert rebuilt and recovered == checked == set(desired_procs(topology(2)))
        assert opened == (set() if bad_status else recovered)
        assert h.coord.recovery_required == h.coord.fatal.is_set() == bad_status
        assert all(s.state == ("STOPPED" if bad_status else "RUNNING") for s in h.sup.status())

    asyncio.run(main())


@pytest.mark.covers(edges=("ctrl",), ladder=(5,), kinds=("framework",))
@pytest.mark.parametrize("growth", [True, False])
def test_explicit_resize_plan_keeps_intersection_alive(harness: Harness, monkeypatch: pytest.MonkeyPatch,
                                                      growth: bool) -> None:
    """An opt-in plan supplied by the test planner. No communicator is assumed for the retained ranks."""
    h = harness
    case = "witness-NeverInPlaceGrowth" if growth else "witness-NeverInPlace"
    states = trace("Mesh", case)
    assert states[0]["resizable_mesh"] and states[-1]["phase"] == "open"
    preserved = dict(h.hosts)
    extra = ProcId(h.first.host, "worker", 2)
    plan = ProcessPlan(extra, OLD, [], code_root=h.hosts[h.first].spec.plan.code_root)

    def mesh(n: int) -> Topology:
        hosts = [HostSpec(p.host, "unused", "unused") for p in preserved]
        places = [RankPlacement(p.index, p.host, p.index) for p in [*preserved, extra][:n]]
        return Topology(hosts, Mesh({"tp": n}), places, [RoleSpec("worker", [], per_rank=True)])

    h.sup.topology = mesh(2 if growth else 3)
    dst = mesh(3 if growth else 2)
    h.action_plan = ActionPlan(procs=h.action_plan.procs, topology=dst,
                               spawn=[plan] if growth else [], stop=[] if growth else [extra])
    if not growth:
        h.sup.procs[extra] = _Proc(DesiredProc(extra, [], [], {}), ProcSpec(extra, OLD, plan, "", ""), "RUNNING")
    changed: list[ProcId] = []

    async def launch(s: ProcessPlan, identity: Identity, topo: Topology, *,
                     start_paused: bool, env: dict[str, str] | None = None) -> Result[None]:
        assert growth and s == plan and topo == dst and start_paused
        assert all(host.paused for host in preserved.values())
        ps = ProcSpec(s.proc, identity, s, "", "127.0.0.1", start_paused=True)
        h.sup.procs[s.proc] = _Proc(DesiredProc(s.proc, [], [], {}), ps, "RUNNING")
        host = h.hosts[s.proc] = ProcessHost(ps)
        monkeypatch.setattr(host.rpc, "defer", Capture)
        changed.append(s.proc)
        return Ok(None)

    async def stop(p: ProcId) -> Result[None]:
        assert not growth and p == extra and all(host.paused for host in preserved.values())
        assert [s["rank"] for s in states if s["op"] == "Stop"] == [3]
        h.sup.procs[p].state = "STOPPED"
        changed.append(p)
        return Ok(None)

    async def main() -> None:
        monkeypatch.setattr(h.sup, "launch", launch)
        monkeypatch.setattr(h.sup, "stop", stop)
        await h.coord.start()
        result = await h.coord.submit(ChangeSet(OLD, topology=dst))
        assert result.status == "committed" and not result.restarted
        assert h.sup.topology == dst and changed == [extra] and (extra in h.sup.procs) == growth
        assert all(h.hosts[p] is host and h.unit_of(p).version == 2 for p, host in preserved.items())
        assert all(not host.paused and host.identity == result.new_identity for host in h.hosts.values())

    asyncio.run(main())
