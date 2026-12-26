"""Two real ranks, a serving ingress, and the production control and process hosts."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import msgspec
import zmq.asyncio

from core.change.build import adopt_descendants
from core.change.protocol import Commit
from core.change.types import ChangeSet, StateRequest
from core.common.ids import HostId, ProcId, UnitId
from core.common.result import Result, fail
from core.control.client import ControlClient
from core.control.host import ControlPlane, ingest
from core.supervisor import HostSpec, Mesh, RankPlacement, RoleSpec, Topology

REPO = Path(__file__).resolve().parents[3]
HOST = HostId("trial")
ADDRESS = "127.0.0.1"
WORKER = """
[unit]
id = "exercise"
kind = "state"
entry = "exercise.unit:Unit"
process = ["worker"]
[provides]
services = ["proc.loop@1"]
[requires]
services = ["comm.group@1"]
[capabilities]
actions = ["reduce"]
captures_graph = true
[state]
drain_on_reload = false
"""
INGRESS = """
[unit]
id = "entry"
kind = "logic"
entry = "entry.unit:Entry"
process = ["ingress"]
[provides]
services = ["proc.loop@1"]
"""
SERVER = r'''
import os
import time
from pathlib import Path

class Entry:
    def __init__(self, ctx, config):
        self.journal = Path(os.environ["TRIAL"]) / "requests"
        ctx.provide("proc.loop@1", self)

    def step(self):
        with self.journal.open("a") as f:
            print(os.getpid(), time.monotonic(), file=f)
        time.sleep(0.02)
        return 0
'''
RANK = r'''
from pathlib import Path
import os
import time

import torch
import torch.distributed as dist
from core.context.resources import ResourceKind

VERSION = 1

class Unit:
    def __init__(self, ctx, config):
        self.rank = ctx.instance.proc.index
        self.root = Path(os.environ["TRIAL"])
        self.pg = ctx.use("comm.group@1").device_group
        self.cuda = self.pg is not None
        self.graph = None
        if self.cuda and os.environ.get("TRIAL_VMM"):
            from .mapping import NV18VMMAllocation

            device = torch.device("cuda", torch.cuda.current_device())
            alloc = NV18VMMAllocation.lease(ctx, "mapping", 4096, 4096, self.rank, 2, self.pg, device)
            class View:
                __cuda_array_interface__ = {"shape": (1,), "typestr": "<f4",
                                            "data": (alloc.local_in_va, False), "version": 3}
            self.value = torch.as_tensor(View(), device=device)
            assert self.value.data_ptr() == alloc.local_in_va
            self.note(f"mapping {alloc.local_in_va} {alloc.mc_in_va} {alloc.local_sig_va}")
        else:
            self.value = torch.tensor([self.rank + 1.0], device="cuda" if self.cuda else "cpu")
        self.reduce("boot")
        if self.cuda:
            rec = ctx.platform.graph()
            with rec.warmup():
                self.value.add_(1)
            with rec.capture() as self.graph:
                self.value.add_(1)
            ctx.retire("test graph", self.graph.close, ResourceKind.GRAPH)
        self.turns = 0
        ctx.on_action("reduce", self)
        ctx.provide("proc.loop@1", self)

    def note(self, text):
        with (self.root / f"rank-{self.rank}").open("a") as f:
            print(time.monotonic(), os.getpid(), VERSION, text, file=f)

    def reduce(self, phase):
        self.note(f"enter {phase}")
        self.value.fill_(self.rank + 1.0)
        work = dist.all_reduce(self.value, group=self.pg, async_op=True)
        if self.rank == 0 and phase in ("error", "death", "sticky"):
            self.note(f"enqueued {phase}")
            (self.root / "in-flight").touch()
        work.wait()
        assert self.value.item() == 3
        self.note(f"sum=3 {phase}")

    def prepare(self, args):
        self.fault = args["fault"]
        self.note(f"prepare {self.fault}")
        if self.rank == 1 and self.fault == "before":
            raise RuntimeError("local preparation rejected")

    def execute(self, args):
        if self.rank == 1 and self.fault in ("error", "death", "sticky"):
            # Wait until the peer actually entered the collective.
            while not (self.root / "in-flight").exists():
                time.sleep(0.005)
            (self.root / "in-flight").unlink()
            self.note(f"inject {self.fault}")
            if self.fault == "death":
                os._exit(74)
            if self.fault == "sticky":
                torch.index_select(self.value, 0, torch.tensor([9], device="cuda"))
                torch.cuda.synchronize()
                raise AssertionError("missing device assert")
            raise RuntimeError("injected execution failure")
        self.reduce(self.fault)

    def abort(self):
        self.note(f"abort {self.fault}")

    def commit(self):
        self.note(f"commit {self.fault}")
        if self.rank == 1 and self.fault == "commit":
            raise RuntimeError("injected commit hook failure")

    def step(self):
        if self.graph is not None:
            self.value.zero_()
            self.graph.replay()
            assert self.value.item() == 1
        if self.turns % 50 == 0:
            self.note(f"step graph={self.graph is not None}")
        self.turns += 1
        time.sleep(0.01)
        return 0

    def quiesce(self):
        if self.cuda:
            torch.cuda.synchronize()
        return 0
'''


async def wait_for_steps(root: Path, cp: ControlPlane, version: int, cuda: bool) -> list[int]:
    pids = [cp.sup.local_pid(ProcId(HOST, role, i)) for role, i in (("worker", 0), ("worker", 1), ("ingress", 0))]
    workers = [root / f"rank-{i}" for i in range(2)]
    async with asyncio.timeout(20):
        while not (all(p.is_file() and f"{pid} {version} step graph={cuda}" in p.read_text()
                       for pid, p in zip(pids[:2], workers, strict=True))
                   and (root / "requests").exists() and str(pids[2]) in (root / "requests").read_text()):
            await asyncio.sleep(0.025)
    assert all(s.state == "RUNNING" and s.identity == cp.coord.identity for s in cp.sup.status())
    return [int(p) for p in pids if p is not None]


async def _boot(root: Path, ws: Path, cuda: bool, backend: str, vmm: Path | None = None
                ) -> tuple[ControlPlane, ControlClient, asyncio.subprocess.Process, zmq.asyncio.Context]:
    root.mkdir(exist_ok=True, parents=True)
    with socket.socket() as sock:
        sock.bind((ADDRESS, 0))
        address = f"tcp://{ADDRESS}:{sock.getsockname()[1]}"
    env = {"TRIAL": str(root), **({"TRIAL_VMM": "1"} if vmm is not None else {})}
    topo = Topology([HostSpec(HOST, ADDRESS, str(root / "snapshots"), gpus=[0, 1])], Mesh({"tp": 2}),
                    [RankPlacement(i, HOST, i) for i in range(2)],
                    [RoleSpec("worker", [UnitId("worker.comm"), UnitId("exercise")], per_rank=True,
                              env=env, platform="cuda_graph" if cuda else "torch_eager"),
                     RoleSpec("ingress", [UnitId("entry")], hosts=[HOST], leads_epochs=True, env=env)])
    zctx = zmq.asyncio.Context()
    cp = ControlPlane(zctx, host=HOST, bind=ADDRESS, state_dir=root / "control")
    client = ControlClient(zctx, cp.address)
    agent: asyncio.subprocess.Process | None = None
    try:
        await cp.start()
        with (root / "agent.log").open("wb") as log:
            agent = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "core.nodeagent", "--host", HOST, "--address", ADDRESS, "--supervisor", cp.address,
                "--root", str(root / "snapshots"), "--run-root", str(root / "workers"),
                "--platform", json.dumps({"name": backend}), start_new_session=True,
                stdout=log, stderr=asyncio.subprocess.STDOUT)
        (await cp.sup.wait_for_hosts([HOST], 15)).unwrap()
        assert (await cp.boot(ingest(cp.blobs, ws), topo, {"comm.size": 2, "comm.rendezvous": address, "comm.device_backend": backend})).unwrap().status == "committed"
    except BaseException:
        await _stop(cp, client, agent, zctx)
        raise
    return cp, client, agent, zctx


async def _stop(cp: ControlPlane, client: ControlClient, agent: asyncio.subprocess.Process | None,
                zctx: zmq.asyncio.Context) -> None:
    client.close()
    await cp.sup.terminate_all()
    cp.close()
    if agent is not None:
        if agent.returncode is None:
            os.killpg(agent.pid, signal.SIGKILL)
        await agent.wait()
    zctx.destroy(linger=0)


async def run_trial(root: Path, cuda: bool, vmm: Path | None = None) -> None:
    adopt_descendants()  # The test kills its node agent. Collect the ranks it leaves behind.
    root.mkdir(exist_ok=True, parents=True)
    ws = root / "ws"
    shutil.copytree(REPO / "engine", ws / "engine", ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
    for name, manifest, code in (("exercise", WORKER, RANK), ("entry", INGRESS, SERVER)):
        dest = ws / "engine" / name
        dest.mkdir()
        (dest / "__init__.py").touch()
        (dest / "unit.toml").write_text(manifest)
        (dest / "unit.py").write_text(code)
    if vmm is not None:
        assert cuda
        shutil.copyfile(vmm, ws / "engine/exercise/mapping.py")
    backend = "nccl" if cuda else "gloo"
    cp, client, agent, zctx = await _boot(root, ws, cuda, backend, vmm)
    try:
        pids = await wait_for_steps(root, cp, 1, cuda)
        timeout = cp.sup.tun.heartbeat_timeout_s
        initial = cp.coord.identity
        print("start", backend, initial, pids, "heartbeat", timeout, flush=True)
        assert timeout == 5.0
        change = (await client.change(ws)).unwrap()
        for module, name in (("core.manifest.unit", "check_tree"), ("core.deps.unit", "plan")):
            count = (root / "requests").stat().st_size
            original = getattr(sys.modules[module], name)

            def slow(*args: Any) -> Any:
                time.sleep(timeout + 1)
                return original(*args)

            start = time.monotonic()
            with patch.object(sys.modules[module], name, slow):
                checked = (await client.check(change)).unwrap()
            elapsed = time.monotonic() - start
            served = sum(1 for row in (root / "requests").read_bytes()[count:].splitlines() if row)
            print("slow", name, round(elapsed, 3), "requests", served, "identity", checked.candidate, flush=True)
            assert elapsed > timeout and served > 100 and checked.candidate == initial
            assert pids == await wait_for_steps(root, cp, 1, cuda) and not cp.coord.fatal.is_set()

        version = 1
        if vmm is not None:
            for version in range(2, 6):
                src = RANK.replace("VERSION = 1", f"VERSION = {version}")
                (ws / "engine/exercise/unit.py").write_text(src)
                edit = (await client.change(ws)).unwrap()
                result = (await client.apply(edit)).unwrap().result
                assert result.status == "committed" and result.new_identity != initial
                initial = cp.coord.identity
                assert pids == await wait_for_steps(root, cp, version, cuda)
                for rank in range(2):
                    rows = (root / f"rank-{rank}").read_text().splitlines()
                    mapped = [line.split(" mapping ")[1] for line in rows if " mapping " in line]
                    assert len(mapped) == version and len(set(mapped)) == 1, mapped
                    print("VMM handoff", version, initial, pids[rank], mapped[-1], flush=True)

        cases = ["before", "error", "death"]
        if cuda:
            cases.append("sticky")
        for fault in cases:
            start = time.monotonic()
            request = StateRequest(UnitId("exercise"), "reduce", {"fault": fault})
            async with asyncio.timeout(50):
                result = await cp.coord.submit(ChangeSet(initial, state=[request], state_only=True))
            elapsed = time.monotonic() - start
            new = await wait_for_steps(root, cp, version, cuda)
            events = [(k, d) for cid, k, d in cp.log.events() if cid == result.change_id]
            print(fault, result.status, round(elapsed, 3), pids, "->", new, result.diagnostics, events, flush=True)
            assert not cp.coord.recovery_required and cp.coord.identity == initial
            assert result.status == "aborted"
            assert (new == pids) == (fault == "before")
            if fault in ("error", "death", "sticky"):
                assert f"enqueued {fault}" in (root / "rank-0").read_text()
                assert not set(new) & set(pids)
                if fault == "sticky":
                    assert "missing device assert" not in str(result.diagnostics)
                assert [k for k, _ in events if k.startswith("group_")] == [
                    "group_ready", "group_revoked", "group_restored"]
            for i in range(2):
                journal = (root / f"rank-{i}").read_text()
                assert "enter before" not in journal
                if fault != "before":
                    assert f"abort {fault}" not in journal
            pids = new

        call = cp.sup.call

        async def drop(proc: ProcId, msg: msgspec.Struct, **kwargs: Any) -> Result[msgspec.Struct]:
            reply = await call(proc, msg, **kwargs)
            if isinstance(msg, Commit) and proc.index == 1:
                return fail("test", "commit", "lost ACK", code="test.lost_ack")
            return reply

        (ws / "engine/exercise/unit.py").write_text(RANK.replace("VERSION = 1", f"VERSION = {version + 1}"))
        update = (await client.change(ws)).unwrap()
        with patch.object(cp.sup, "call", drop):
            result = (await client.apply(update)).unwrap().result
        assert result.status == "committed" and cp.log.decision(result.change_id) == "commit", result
        assert cp.coord.identity == result.new_identity != initial
        forward = await wait_for_steps(root, cp, version + 1, cuda)
        assert not set(pids) & set(forward)
        print("lost commit ack: recovered forward", cp.coord.identity, forward, flush=True)
        async with asyncio.timeout(50):
            ok_res = await cp.coord.submit(ChangeSet(cp.coord.identity, state=[StateRequest(UnitId("exercise"), "reduce", {"fault": "ok"})], state_only=True))
        assert ok_res.status == "committed" and ok_res.state_version == 1 and not cp.coord.recovery_required and forward == await wait_for_steps(root, cp, version + 1, cuda)
        start = time.monotonic()
        agent.kill()
        await agent.wait()
        await asyncio.wait_for(cp.coord.fatal.wait(), timeout + 3)
        elapsed = time.monotonic() - start
        print("machine lost", round(elapsed, 3), cp.sup.status(), flush=True)
        assert cp.coord.recovery_required and all(p.state == "LOST" for p in cp.sup.status())
        assert all(cp.sup.endpoint(p.proc, "rpc") is None for p in cp.sup.status())
        async with asyncio.timeout(timeout):
            for pid in forward:
                while True:
                    waited, status = os.waitpid(pid, os.WNOHANG)
                    if waited:
                        assert os.waitstatus_to_exitcode(status) == -signal.SIGKILL
                        break
                    await asyncio.sleep(0.02)
        print("reaped after agent death", forward, flush=True)
    finally:
        await _stop(cp, client, agent, zctx)
    cp2, client2, agent2, zctx2 = await _boot(root / "commit-fence", ws, cuda, backend)
    try:
        async with asyncio.timeout(50):
            res = await cp2.coord.submit(ChangeSet(cp2.coord.identity, state=[StateRequest(UnitId("exercise"), "reduce", {"fault": "commit"})], state_only=True))
        events = [(k, d) for cid, k, d in cp2.log.events() if cid == res.change_id]
        assert res.status == "failed" and cp2.coord.recovery_required and cp2.coord.fatal.is_set()
        assert res.state_version == 0 and cp2.coord.state_version == 0 and cp2.log.decision(res.change_id) == "commit"
        assert "change.commit_hook_failed" in str(events) and any(d.code == "change.state_lost_on_rebuild" for d in res.diagnostics)
        assert [k for k, _ in events if k.startswith("group_")] == ["group_ready", "group_revoked"] and all(s.state != "RUNNING" for s in cp2.sup.status())
    finally:
        await _stop(cp2, client2, agent2, zctx2)
    print("PASS", backend, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--vmm", type=Path, help="exercise a real multicast allocator across four group reloads")
    args = parser.parse_args()
    asyncio.run(run_trial(args.root.resolve(), args.cuda, args.vmm))
