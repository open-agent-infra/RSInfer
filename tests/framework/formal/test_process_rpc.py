"""Replay reports while Supervisor.spawn and Supervisor.stop wait on real RPC await points."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import msgspec
import pytest

from core.common.result import Failed, Ok, Result, fail
from core.nodeagent.agent import AgentTunables, NodeAgent
from core.supervisor.protocol import (CheckIn, Exited, Heartbeat, ProcBeat, Register, Registered, Spawn,
                                      Spawned, Stop, Stopped)
from core.supervisor.supervisor import _Proc
from core.supervisor.topology import desired_procs
from platforms.base import PlatformInfo
from tests.framework.change.harness import Harness, harness as harness
from tests.framework.formal.replay import trace
from tests.units.core.test_deps import topology
from unit.runtime import ProcessPlan


@pytest.mark.covers(edges=("ctrl",), ladder=(5,), kinds=("framework",))
@pytest.mark.parametrize("case", ["witness-NeverCheckInWins", "witness-NeverExitWins", "witness-NeverRejoined",
                                  "witness-NeverRace", "mutant-ClobberCheckIn", "mutant-LostHost",
                                  "mutant-Revive", "mutant-FutureIsStale", "mutant-StickStopping"])
def test_rpc_interleaving(harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    sup, p = harness.sup, harness.target
    initial = sup.procs[p]
    initial.state = "DECLARED"
    platform = PlatformInfo("fake")

    async def main() -> None:
        loop = asyncio.get_running_loop()
        spawning: asyncio.Future[Result[msgspec.Struct]] = loop.create_future()
        stopping: asyncio.Future[Result[msgspec.Struct]] = loop.create_future()
        tasks: list[asyncio.Task[Result[None]]] = []
        sent: list[msgspec.Struct] = []

        async def call(address: str, msg: msgspec.Struct, *, timeout: float) -> Result[msgspec.Struct]:
            sent.append(msg)
            assert isinstance(msg, (Spawn, Stop))
            return await (spawning if isinstance(msg, Spawn) else stopping)

        monkeypatch.setattr(sup.client, "call", call)
        (await sup._register(Register(p.host, "original", platform))).unwrap()
        sup.tun = msgspec.structs.replace(sup.tun, monitor_interval_s=0)
        divergence = False
        try:
            for state in trace("ProcessRPC", case)[1:]:
                op = state["op"]
                generation = sup.procs[p].spec.incarnation
                if op == "Lose":
                    sup.hosts[p.host].last_seen = 0
                    monitor = asyncio.create_task(sup._monitor())
                    try:
                        loss = await asyncio.wait_for(sup.losses.get(), 1)
                        assert loss.host == p.host
                    finally:
                        monitor.cancel()
                        await asyncio.gather(monitor, return_exceptions=True)
                elif op == "Register":
                    assert (await sup._register(Register(p.host, "next", platform))).unwrap() == Registered(True)
                elif op == "Spawn":
                    tasks.append(asyncio.create_task(sup.spawn(initial.desired, initial.spec)))
                    await asyncio.sleep(0)
                    if sup.hosts[p.host].lost:
                        assert not sent and isinstance(tasks[-1].result(), Failed)
                elif op == "Create":
                    assert any(isinstance(m, Spawn) for m in sent)
                elif op == "CheckIn":
                    sup._check_in(CheckIn(p, generation, initial.spec.identity, {}, [], [], [], [])).unwrap()
                elif op == "Spawned":
                    spawning.set_result(Ok(Spawned(p)))
                elif op == "SpawnTimeout":
                    spawning.set_result(fail("test", "spawn", "timed out", code="ipc.timeout"))
                    result = await tasks[0]
                    assert isinstance(result, Ok) == (sup.proc_state(p) == "RUNNING")
                elif op == "Stop":
                    tasks.append(asyncio.create_task(sup.stop(p)))
                    await asyncio.sleep(0)
                elif op == "NotYetSeen":
                    # Stop overtakes the Spawn request. The agent still knows only the old incarnation.
                    agent = NodeAgent(host=p.host, address="agent", supervisor="control", snapshot_root=tmp_path,
                                      run_root=tmp_path, platform=platform, tun=AgentTunables())
                    agent.procs[p] = cast(Any, SimpleNamespace(spec=initial.spec))
                    stopping.set_result(await agent.stop(p, 0, generation))
                    assert isinstance(await tasks[-1], Failed)
                elif op == "StopTimeout":
                    stopping.set_result(fail("test", "stop", "timed out", code="ipc.timeout"))
                    result = await tasks[-1]
                    assert isinstance(result, Ok) == (sup.proc_state(p) == "STOPPED")
                    assert sup.proc_state(p) != "STOPPING"
                elif op == "Stopped":
                    stopping.set_result(Ok(Stopped(p, 0, False)))
                    (await tasks[-1]).unwrap()
                elif op == "Exited":
                    sup._exited(Exited(p, generation, 0))
                else:
                    assert op == "Heartbeat"
                    sup._heartbeat(Heartbeat(p.host, [ProcBeat(p, generation, "exited", 0)]))
                if state["state"] != sup.proc_state(p):
                    assert case.startswith("mutant-"), (op, state, sup.status())
                    divergence = True
                    break
            assert divergence == case.startswith("mutant-")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(main())


@pytest.mark.parametrize("via", ["exit", "heartbeat", "none"])
def test_stop_confirmation_survives_rpc_timeout(harness: Harness, monkeypatch: pytest.MonkeyPatch, via: str) -> None:
    sup, p = harness.sup, harness.target

    async def timeout_after_report(address: str, msg: msgspec.Struct, *, timeout: float) -> Result[msgspec.Struct]:
        assert sup.proc_state(p) == "STOPPING"
        assert isinstance(msg, Stop)
        if via == "exit":
            sup._exited(Exited(p, msg.incarnation, 7))
        if via == "heartbeat":
            sup._heartbeat(Heartbeat(p.host, [ProcBeat(p, msg.incarnation, "exited", 7)]))
        return fail("test", "stop", "lost", code="ipc.timeout")

    async def main() -> None:
        (await sup._register(Register(p.host, "agent", PlatformInfo("fake")))).unwrap()
        monkeypatch.setattr(sup.client, "call", timeout_after_report)
        result = await sup.stop(p)
        assert isinstance(result, Failed) == (via == "none")
        assert sup.proc_state(p) == ("LOST" if via == "none" else "STOPPED")
        assert sup.procs[p].exit_code == (None if via == "none" else 7)

    asyncio.run(main())


def test_join_epoch_is_not_a_topology_change(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    sup = harness.sup
    topo = topology()
    desired, = desired_procs(topo).values()
    identity = harness.coord.identity
    plan = ProcessPlan(desired.proc, identity, [])
    sup.procs.clear()
    spec = sup._spec(topo, desired, identity, lambda _: plan)
    restored = msgspec.structs.replace(spec, incarnation=3, start_epoch=7)
    sup.procs[desired.proc] = _Proc(desired, restored, "RUNNING")

    async def unexpected(*args: object) -> None:
        pytest.fail("a boot-only epoch triggered a second restart")

    async def main() -> None:
        (await sup._register(Register(desired.proc.host, "agent", PlatformInfo("fake")))).unwrap()
        monkeypatch.setattr(sup, "stop", unexpected)
        diff = (await sup.apply_topology(topo, identity, {}, lambda _: plan)).unwrap()
        assert diff.keep == [desired.proc] and not diff.restart

    asyncio.run(main())
