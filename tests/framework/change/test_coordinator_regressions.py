"""Regressions for two coordinator bugs: fragmented role batches and a killing observer.

Both run on a stub supervisor and the real sqlite event log (no transport): the first drives
``_execute`` directly with a load-time rendezvous, the second drives the single change worker
through ``submit``. On the unfixed code the first deadlocks (a role's ranks land in separate
batches) and the second hangs on the change after a raising ``on_result`` observer.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Iterable
from pathlib import Path
from typing import cast

import msgspec
import pytest

from core.change.blobs import BlobStore
from core.change.coordinator import Coordinator, PlanInput, _Run
from core.change.eventlog import EventLog
from core.change.state import IdentityManifest
from core.change.types import ActionPlan, ChangeSet, ProcActions
from core.common.ids import HostId, Identity, ProcId
from core.common.result import Ok, Result
from core.supervisor.supervisor import ProcStatus, Supervisor, SupervisorTunables
from core.supervisor.topology import Mesh, Topology
from unit.runtime.types import ProcessPlan

OLD = Identity("old")


class _EmptyPlanner:
    async def plan(self, inp: PlanInput) -> Result[ActionPlan]:
        return Ok(ActionPlan())


class _StubSup:
    """``relaunch``/``launch`` block until every process of the same role has arrived, the way
    ranks that compute together rendezvous while they load. A role split across batches never
    fills its rendezvous."""

    def __init__(self, blobs: BlobStore, groups: dict[str, int]) -> None:
        self.handlers: dict[type[msgspec.Struct], object] = {}
        self.blobs = blobs
        self.tun = SupervisorTunables()
        self.topology: Topology | None = None
        self.groups = groups
        self.arrived: dict[str, int] = {}
        self.ready: dict[str, asyncio.Event] = {}
        self.batches: list[list[ProcId]] = []
        self.current: list[ProcId] = []
        self.relaunched: list[ProcId] = []
        self.launched: list[ProcId] = []

    def status(self) -> list[ProcStatus]:
        return []

    async def relaunch(self, plan: ProcessPlan, identity: Identity, topo: Topology, *,
                       start_paused: bool = False) -> Result[None]:
        self.relaunched.append(plan.proc)
        return await self._rendezvous(plan.proc)

    async def launch(self, plan: ProcessPlan, identity: Identity, topo: Topology, *,
                     start_paused: bool = False) -> Result[None]:
        self.launched.append(plan.proc)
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
@pytest.mark.parametrize("mode", ["restart", "spawn"])
def test_role_batches_start_together_even_when_the_plan_interleaves_roles(tmp_path: Path, mode: str) -> None:
    async def main() -> None:
        blobs = BlobStore(tmp_path / "blobs")
        log = EventLog(tmp_path / "events.sqlite", blobs)
        sup = _StubSup(blobs, groups={"train": 2, "infer": 1})
        sup.topology = _topo()
        coord = Coordinator(cast(Supervisor, sup), log, planner=_EmptyPlanner())
        # A plan ordered by host (as core.deps builds it) interleaves roles: train, infer, train.
        train0 = ProcId(HostId("host-a"), "train", 0)
        infer0 = ProcId(HostId("host-b"), "infer", 0)
        train1 = ProcId(HostId("host-c"), "train", 1)
        order = [train0, infer0, train1]
        topo = sup.topology
        assert topo is not None
        if mode == "restart":
            plan = ActionPlan(procs=[ProcActions(p, restart=ProcessPlan(p, OLD, [])) for p in order], topology=topo)
        else:
            plan = ActionPlan(spawn=[ProcessPlan(p, OLD, []) for p in order], topology=topo)
        run = _Run(1, ChangeSet(base=OLD), plan, OLD, old_topology=topo)

        original = Coordinator._started

        async def recording(starts: Iterable[Awaitable[Result[None]]]) -> None:
            batch: list[ProcId] = []
            sup.batches.append(batch)
            sup.current = batch
            await original(starts)

        setattr(coord, "_started", recording)
        # On the unfixed code the first train batch waits for its peer in a later batch forever.
        await asyncio.wait_for(coord._execute(run, IdentityManifest()), timeout=3.0)

        assert all(len({p.role for p in b}) == 1 for b in sup.batches), sup.batches
        train_batches = [b for b in sup.batches if train0 in b]
        assert len(train_batches) == 1 and set(train_batches[0]) == {train0, train1}
        assert [infer0] in sup.batches
        started = set(run.restarted if mode == "restart" else run.spawned)
        assert started == {train0, infer0, train1}
        assert set(sup.relaunched if mode == "restart" else sup.launched) == {train0, infer0, train1}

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
