"""Snapshot readers, publication, retained identities and bounded prune batches."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import os
from pathlib import Path
from typing import Any

import msgspec
import pytest

from core.change.coordinator import _Run
from core.change.queue import Queued
from core.change.state import IdentityManifest
from core.change.types import ActionPlan, ChangeSet
from core.common.ids import Identity, ProcId
from core.common.result import Failed
from core.control.host import ControlPlane, ControlTunables
from core.nodeagent.agent import AgentTunables, NodeAgent
from core.supervisor.protocol import Materialize, ProcSpec, Spawn
from platforms.base import PlatformInfo
from tests.framework.change.harness import Harness, OLD, harness as harness
from tests.framework.formal.replay import trace
from tests.framework.support import PROC
from unit.runtime import ProcessPlan


def agent_at(tmp: Path) -> NodeAgent:
    return NodeAgent(host=PROC.host, address="", supervisor="", snapshot_root=tmp / "snap", run_root=tmp / "runs",
                     platform=PlatformInfo("fake"), tun=AgentTunables(snapshot_retention=0))


@pytest.mark.covers(edges=("ctrl",), kinds=("framework",))
def test_spawn_pins_until_process_registration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert [s["op"] for s in trace("Snapshots", "mutant-PruneSpawn")] == ["Init", "Spawn", "Prune"]
    agent = agent_at(tmp_path)
    source = agent.snapshot_dir(OLD)
    entered = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]

    async def creating(*args: Any, **kw: Any) -> asyncio.subprocess.Process:
        i = msgspec.msgpack.decode(Path(args[-1]).read_bytes(), type=ProcSpec).proc.index
        entered[i].set()
        await release[i].wait()
        raise OSError("no child created")

    async def start(i: int) -> None:
        p = ProcId(PROC.host, PROC.role, i)
        req = Spawn(ProcSpec(p, OLD, ProcessPlan(p, OLD, []), "", ""))
        with pytest.raises(OSError, match="no child"):
            await agent._dispatch(agent.registry.wrap(req, agent.me), req)

    async def main() -> None:
        h = agent.cache.put(b"code")
        (await agent.materialize(Materialize(OLD, {"engine/a.py": h}))).unwrap()
        monkeypatch.setattr(asyncio, "create_subprocess_exec", creating)
        tasks = [asyncio.create_task(start(i)) for i in range(2)]
        try:
            await asyncio.wait_for(asyncio.gather(*(e.wait() for e in entered)), 2)
            for i, task in enumerate(tasks):
                agent._prune([])
                assert source.exists(), "GC removed the code root during spawn"
                release[i].set()
                await task
            agent._prune([])
            assert not source.exists()
        finally:
            for event in release:
                event.set()
            await asyncio.gather(*tasks)

    asyncio.run(main())


@pytest.mark.parametrize("case", ["witness-NeverShared", "mutant-BooleanPin", "mutant-BusyGC"])
def test_control_plane_never_prunes_a_reader(tmp_path: Path, harness: Harness, case: str) -> None:
    cp = ControlPlane(harness.ctx, host=PROC.host, bind="127.0.0.1", state_dir=tmp_path / "control",
                      control_tun=ControlTunables(snapshot_retention=1))
    files = {"engine/a.py": cp.blobs.put(b"a")}
    reader = cp.snapshot(files)
    states = trace("Snapshots", case)
    with ExitStack() as cleanup:
        cleanup.callback(cp.close)
        holds = {i: cleanup.enter_context(ExitStack()) for i in (1, 2)}
        for state in states[1:]:
            op = state["op"]
            if op == "Pin":
                assert holds[state["who"]].enter_context(cp.analysing(files)) == reader
            elif op == "Unpin":
                holds[state["who"]].close()
            else:
                assert op == "Prune"
            cp.coord.busy = state["busy"]
            os.utime(reader.parent, (1, 1))
            cp.snapshot({"engine/b.py": cp.blobs.put(b"b")})
            assert reader.parent not in cp.prune_snapshots()
            assert (reader / "a.py").read_bytes() == b"a"
        if case == "mutant-BooleanPin":
            assert cp._pins[reader.parent] == 2
        cp.coord.busy = False
        for hold in holds.values():
            hold.close()
        assert not cp._pins and reader.parent in cp.prune_snapshots()


@pytest.mark.parametrize("method", ["copy", "link", "corrupt"])
def test_publication_and_donor_unlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    """The checked-out publisher copies. Substitute only its byte writer for the link refinement."""
    agent = agent_at(tmp_path)
    good = b"hello"
    digest = agent.cache.put(good)
    donor = tmp_path / "donor"
    donor.write_bytes(b"wrong" if method == "corrupt" else good)
    req = Materialize(OLD, {"engine/a.py": digest})
    target = agent.snapshot_dir(OLD)
    original = Path.write_bytes
    writers = 0

    def write(path: Path, data: bytes) -> int:
        nonlocal writers
        assert not target.exists()
        writers += 1
        if method != "copy" and donor.exists():
            os.link(donor, path)
            return len(data)
        return original(path, data)

    async def main() -> None:
        monkeypatch.setattr(Path, "write_bytes", write)
        if method == "corrupt":
            assert isinstance(await agent.materialize(req), Failed)
            assert not target.exists() and not list(agent.snapshot_root.glob(".tmp-*"))
            donor.unlink()
        first, second = await asyncio.gather(agent.materialize(req), agent.materialize(req))
        assert first.unwrap() == second.unwrap()
        assert writers == 1 + int(method == "corrupt")
        dest = target / "engine/a.py"
        if method == "link":
            assert donor.samefile(dest)
            donor.unlink()
        assert dest.read_bytes() == good
        assert not agent._materializing and not agent._materialize_locks[OLD].locked()
        agent._prune([OLD])
        assert target.is_dir()
        agent._prune([])
        assert not target.exists()

    asyncio.run(main())


@pytest.mark.covers(edges=("ctrl", "state"), kinds=("framework",))
def test_every_overlap_of_retention_roots(harness: Harness) -> None:
    c = harness.coord
    blobs = c.log.blobs
    c.tun = msgspec.structs.replace(c.tun, blob_retention=1, blob_grace_s=3600)
    # One hash for every subset of current, candidate, recent, queued and grace.
    hashes = {i: blobs.put(bytes([i])) for i in range(32)}
    for bit, name in enumerate([OLD, Identity("candidate"), Identity("recent")]):
        files = {str(i): h for i, h in hashes.items() if i & (1 << bit) and not i & 8}
        artifacts = {str(i): h for i, h in hashes.items() if i & (1 << bit) and i & 8}
        c.log.record_identity(name, IdentityManifest(files, artifacts=artifacts), None)
    queued = ChangeSet(OLD, {str(i): h for i, h in hashes.items() if i & 8 and i & 1},
                       artifacts={str(i): h for i, h in hashes.items() if i & 8 and not i & 1})
    c.queue.push(Queued(queued))
    cid = c.log.begin(ChangeSet(OLD, artifacts={"gone": hashes[0]}))
    c._running = _Run(cid, ChangeSet(OLD), ActionPlan(), Identity("candidate"))
    for i, h in hashes.items():
        if not i & 16:
            os.utime(blobs._path(h), (1, 1))
    assert c.prune_blobs() == 1
    assert [i for i, h in hashes.items() if not blobs.has(h)] == [0]
    assert c.log.changeset(cid) is not None and c.log.changes()[0].content_purged
    c._running = None
    c.queue.pop(OLD)
    while c.prune_blobs(limit=1):
        assert all(blobs.has(h) for i, h in hashes.items() if i & (1 | 4 | 16))
    assert all(blobs.has(h) == bool(i & (1 | 4 | 16)) for i, h in hashes.items())


def test_new_references_between_prune_batches(harness: Harness) -> None:
    c = harness.coord
    c.tun = msgspec.structs.replace(c.tun, blob_retention=0, blob_grace_s=0, blob_prune_batch=1)
    _, wanted = sorted(c.log.blobs.put(bytes([i])) for i in range(2))

    async def main() -> None:
        first = asyncio.create_task(c.prune_if_due())
        await asyncio.sleep(0)
        c.queue.push(Queued(ChangeSet(OLD, artifacts={"kept": wanted})))
        assert await first == 1
        assert c.prune_blobs() == 0 and c.log.blobs.has(wanted)

    asyncio.run(main())
