"""The supervisor's per-process error handling: a stale ProcId or an unregistered host
fails that one process with a diagnostic, not the whole batch with a KeyError."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import msgspec
import pytest
import zmq.asyncio

from core.change.blobs import BlobStore
from core.common.ids import HostId, Identity, ProcId
from core.common.result import Failed, Ok, Result
from core.supervisor.protocol import CheckIn, ProcSpec, Spawn, Spawned, Stop, Stopped
from core.supervisor.supervisor import Supervisor, _Host, _Proc
from core.supervisor.topology import DesiredProc, HostSpec, Mesh, RankPlacement, RoleSpec, Topology
from platforms.base import PlatformInfo
from unit.runtime import ProcessPlan

IDENTITY = Identity("identity")


def make_supervisor(tmp: Path) -> tuple[Supervisor, zmq.asyncio.Context]:
    zctx = zmq.asyncio.Context()
    sup = Supervisor(zctx, host=HostId("control"), bind_address="127.0.0.1",
                     blobs=BlobStore(tmp / "blobs"))
    return sup, zctx


@pytest.mark.covers(edges=("ctrl",), ladder=(5,), kinds=("framework",))
def test_restart_reports_an_untracked_proc_and_restarts_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sup, zctx = make_supervisor(tmp_path)
    host = HostId("host-a")
    sup.hosts[host] = _Host(host, "agent", PlatformInfo("fake"), time.monotonic())
    p, stale = ProcId(host, "worker", 0), ProcId(host, "worker", 1)
    spec = ProcSpec(p, IDENTITY, ProcessPlan(p, IDENTITY, []), sup.address, "127.0.0.1", incarnation=1)
    sup.procs[p] = _Proc(DesiredProc(p, [], [], {}), spec, "RUNNING")
    sup._incarnation[p] = 1
    sup.procs[stale] = _Proc(DesiredProc(stale, [], [], {}), msgspec.structs.replace(spec, proc=stale), "RUNNING")
    sup.forget(stale)  # a caller may still hold this id from an earlier status()
    calls: list[tuple[str, ProcId]] = []

    async def call(address: str, msg: msgspec.Struct, *, timeout: float) -> Result[msgspec.Struct]:
        assert address == "agent"
        if isinstance(msg, Stop):
            calls.append(("stop", msg.proc))
            return Ok(Stopped(msg.proc, 0, False))
        assert isinstance(msg, Spawn)
        calls.append(("spawn", msg.spec.proc))
        checkin = CheckIn(msg.spec.proc, msg.spec.incarnation, msg.spec.identity, {}, [], [], [], [])
        assert isinstance(sup._check_in(checkin), Ok)
        return Ok(Spawned(msg.spec.proc, 4242))

    monkeypatch.setattr(sup.client, "call", call)

    async def main() -> None:
        try:
            result = await sup.restart([stale, p])
            assert isinstance(result, Failed)
            assert result.has_code("supervisor.no_proc")
            assert [d.subject for d in result.diagnostics] == [str(stale)]
            # the stale id did not abort the batch: p was stopped and spawned again
            assert calls == [("stop", p), ("spawn", p)]
            assert sup._incarnation[p] == 2
            assert sup.procs[p].spec.incarnation == 2 and sup.procs[p].state == "RUNNING"
        finally:
            sup.close()
            zctx.destroy(linger=0)

    asyncio.run(main())


@pytest.mark.parametrize("operation", ["launch", "relaunch"])
def test_spawn_on_an_unregistered_host_leaves_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    sup, zctx = make_supervisor(tmp_path)
    host = HostId("host-a")
    p = ProcId(host, "worker", 0)
    topo = Topology([HostSpec(host, "127.0.0.1", str(tmp_path / "snapshots"))], Mesh({"tp": 1}),
                    [RankPlacement(0, host, 0)], [RoleSpec("worker", [], per_rank=True)])
    plan = ProcessPlan(p, IDENTITY, [])

    async def call(address: str, msg: msgspec.Struct, *, timeout: float) -> Result[msgspec.Struct]:
        raise AssertionError(f"no RPC may leave for an unregistered host: {msg}")

    monkeypatch.setattr(sup.client, "call", call)

    async def main() -> None:
        try:
            if operation == "launch":
                result = await sup.launch(plan, IDENTITY, topo)
            else:
                result = await sup.relaunch(plan, IDENTITY, topo)
            assert isinstance(result, Failed)
            assert result.has_code("supervisor.no_host")
            assert result.diagnostics[0].subject == str(p)
            # no phantom SPAWNING record and no incarnation bump before the host check
            assert sup.procs == {} and p not in sup._incarnation
            await sup.stop_all()
        finally:
            sup.close()
            zctx.destroy(linger=0)

    asyncio.run(main())
