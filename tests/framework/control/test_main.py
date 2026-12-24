"""``core.control``'s entry point: the node agents it starts and stops (doc/specs/control-plane.md §1)."""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
from pathlib import Path
from typing import Any

import pytest

from core.common.ids import HostId
from core.common.result import Diagnostic, Failed
from core.control import __main__ as ctl
from core.supervisor.topology import HostSpec, Mesh, RankPlacement, RoleSpec, Topology


def topology(hosts: int) -> Topology:
    specs = [HostSpec(HostId(f"h{i}"), f"addr{i}", f"/snapshots/h{i}") for i in range(hosts)]
    return Topology(specs, Mesh({"tp": 1}), [RankPlacement(0, HostId("h0"), 0)],
                    [RoleSpec("worker", [], per_rank=True)])


class FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.waited = False

    async def wait(self) -> int:
        self.waited = True
        self.returncode = -signal.SIGKILL
        return self.returncode


class FakeSup:
    def __init__(self) -> None:
        self.tun = argparse.Namespace(rpc_timeout_s=1.0)
        self.stopped = False

    async def wait_for_hosts(self, hosts: list[HostId], timeout: float) -> Failed:
        return Failed([Diagnostic("control", "startup", "no host answered")])

    async def stop_all(self) -> None:
        self.stopped = True


class FakeControlPlane:
    def __init__(self, zctx: object, **kwargs: Any) -> None:
        self.address = "tcp://control:1"
        self.sup = FakeSup()
        self.closed = False

    async def start(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class FakeZmqContext:
    def __init__(self) -> None:
        self.destroyed: list[int | None] = []

    def destroy(self, linger: int | None = None) -> None:
        self.destroyed.append(linger)


def test_a_failed_spawn_stops_the_agents_already_started(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agents are detached sessions: a spawn that fails halfway must not leave them running."""
    started: list[FakeProcess] = []
    killed: list[tuple[int, int]] = []

    async def fake_exec(*args: object, **kwargs: object) -> FakeProcess:
        if started:
            raise OSError(24, "Too many open files")
        started.append(FakeProcess(4242))
        return started[0]

    def fake_killpg(pid: int, sig: int) -> None:
        killed.append((pid, sig))

    monkeypatch.setattr(ctl.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(ctl.os, "killpg", fake_killpg)

    with pytest.raises(OSError):
        asyncio.run(ctl._spawn_agents(topology(2), "tcp://control:1", '{"name": "fake"}', "{}"))

    assert killed == [(4242, signal.SIGKILL)]
    assert [p.waited for p in started] == [True]


def test_shutdown_survives_an_agent_whose_session_is_already_gone(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An agent reaped before the watcher set ``returncode`` has no session left: cleanup goes on."""
    gone, live = FakeProcess(111), FakeProcess(222)
    killed: list[tuple[int, int]] = []
    zctx = FakeZmqContext()
    planes: list[FakeControlPlane] = []

    def fake_killpg(pid: int, sig: int) -> None:
        if pid == gone.pid:
            raise ProcessLookupError
        killed.append((pid, sig))

    async def fake_spawn(*args: object, **kwargs: object) -> list[FakeProcess]:
        return [gone, live]

    def fake_plane(zctx_: object, **kwargs: Any) -> FakeControlPlane:
        planes.append(FakeControlPlane(zctx_))
        return planes[0]

    monkeypatch.setattr(ctl.os, "killpg", fake_killpg)
    monkeypatch.setattr(ctl, "_spawn_agents", fake_spawn)
    monkeypatch.setattr(ctl, "ControlPlane", fake_plane)
    monkeypatch.setattr(ctl.zmq.asyncio, "Context", lambda: zctx)

    topo = tmp_path / "topology.json"
    topo.write_text(json.dumps({
        "hosts": [{"id": "h0", "address": "addr0", "snapshot_root": "/snapshots/h0"}],
        "mesh": {"dims": {"tp": 1}},
        "placement": [{"rank": 0, "host": "h0", "device": 0}],
        "roles": [{"name": "worker", "units": []}],
    }))
    args = argparse.Namespace(
        source=tmp_path, topology=topo, state_dir=tmp_path / "state", host="h0", bind="tcp://control:1",
        config=None, spawn_agents=True, platform='{"name": "fake"}', tunables="{}", proc_tunables="{}",
        agent_tunables="{}",
    )

    assert asyncio.run(ctl.serve(args)) == 1

    assert killed == [(live.pid, signal.SIGKILL)]
    assert gone.waited and live.waited
    assert zctx.destroyed == [0]
    assert planes[0].closed and planes[0].sup.stopped


def test_serve_cleans_up_control_plane_and_zmq_when_spawn_agents_raises(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """If ``_spawn_agents`` raises OSError after ``cp.start()``, serve still tears down cp and zctx."""
    zctx = FakeZmqContext()
    planes: list[FakeControlPlane] = []

    async def failing_spawn(*args: object, **kwargs: object) -> list[FakeProcess]:
        raise OSError(24, "Too many open files")

    def fake_plane(zctx_: object, **kwargs: Any) -> FakeControlPlane:
        planes.append(FakeControlPlane(zctx_))
        return planes[0]

    monkeypatch.setattr(ctl, "_spawn_agents", failing_spawn)
    monkeypatch.setattr(ctl, "ControlPlane", fake_plane)
    monkeypatch.setattr(ctl.zmq.asyncio, "Context", lambda: zctx)

    topo = tmp_path / "topology.json"
    topo.write_text(json.dumps({
        "hosts": [{"id": "h0", "address": "addr0", "snapshot_root": "/snapshots/h0"}],
        "mesh": {"dims": {"tp": 1}},
        "placement": [{"rank": 0, "host": "h0", "device": 0}],
        "roles": [{"name": "worker", "units": []}],
    }))
    args = argparse.Namespace(
        source=tmp_path, topology=topo, state_dir=tmp_path / "state", host="h0", bind="tcp://control:1",
        config=None, spawn_agents=True, platform='{"name": "fake"}', tunables="{}", proc_tunables="{}",
        agent_tunables="{}",
    )

    with pytest.raises(OSError, match="Too many open files"):
        asyncio.run(ctl.serve(args))

    assert len(planes) == 1
    assert planes[0].sup.stopped
    assert planes[0].closed
    assert zctx.destroyed == [0]


def test_kill_agent_skips_killpg_when_already_exited(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_kill_agent`` must not signal a PID whose process already has a returncode."""
    exited = FakeProcess(9999)
    exited.returncode = 0
    killed: list[tuple[int, int]] = []

    def fake_killpg(pid: int, sig: int) -> None:
        killed.append((pid, sig))

    monkeypatch.setattr(ctl.os, "killpg", fake_killpg)
    asyncio.run(ctl._kill_agent(exited))  # type: ignore[arg-type]

    assert killed == []
    assert exited.waited
