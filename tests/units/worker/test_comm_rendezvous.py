"""Tests for ``worker.comm`` ``file://`` rendezvous scoping and multi-rank Gloo lifecycle."""
from __future__ import annotations
import asyncio, json, os, shutil, signal, sys
from pathlib import Path
import pytest, torch.distributed as dist, zmq.asyncio
from core.change.build import adopt_descendants
from core.change.coordinator import RENDEZVOUS_GEN_ENV
from core.change.types import ChangeSet, StateRequest
from core.common.ids import HostId, ProcId, UnitId
from core.control.host import ControlPlane, ingest
from core.supervisor import HostSpec, Mesh, RankPlacement, RoleSpec, Topology
from tests.framework.support import write_tree
from worker.comm.unit import join

REPO, HOST, ADDRESS = Path(__file__).resolve().parents[3], HostId("trial"), "127.0.0.1"
PROBE_TOML = '[unit]\nid="probe"\nkind="state"\nentry="probe.unit:Probe"\nprocess=["worker"]\n[provides]\nservices=["proc.loop@1"]\n[requires]\nservices=["comm.group@1"]\n[capabilities]\nactions=["set_val","fail_exec"]\n[state]\ndrain_on_reload=false\n'
PROBE_PY = (
    'import json, os, time\nfrom pathlib import Path\nimport torch\nfrom core.context.resources import ResourceKind\nVERSION = 1\n'
    'class Probe:\n    def __init__(self, ctx, cfg):\n        self.r, self.g, self._p, self._n = ctx.instance.proc.index, ctx.use("comm.group@1"), 0, 0\n'
    '        self.out, self.buf = Path(os.environ["TRIAL"]) / f"r{self.r}.json", ctx.retain("b", "v1", lambda: [0], lambda b: b.clear(), kind=ResourceKind.BACKING)\n'
    '        if self.g.size > 1: assert self.g.reduce(torch.tensor([float(self.r + 1)])).item() == 3.0\n        for a in ("set_val", "fail_exec"): ctx.on_action(a, self)\n        ctx.provide("proc.loop@1", self)\n'
    '    def prepare(self, a): self._n = int(a.get("val", self.buf[0]))\n    def execute(self, a):\n        if self.r == 1 and a.get("boom"): raise RuntimeError("boom")\n        self._p, self.buf[0] = self.buf[0], self._n\n'
    '    def abort(self): self.buf[0] = self._p\n    def commit(self): pass\n    def step(self):\n        t = self.out.with_suffix(".tmp")\n        t.write_text(json.dumps({"pid": os.getpid(), "v": VERSION, "n": self.g.size, "c": self.g.collectives, "val": self.buf[0], "gen": os.environ.get("RSINFER_RENDEZVOUS_GEN", "")}))\n        t.replace(self.out)\n        time.sleep(0.01)\n        return 0\n'
)

@pytest.mark.covers(edges=("state",), ladder=(2, 5), kinds=("state",))
@pytest.mark.parametrize(("rdz", "gen", "exp"), [
    ("file:///tmp/rdz", "a-2", "file:///tmp/rdz.a-2"), ("file:///tmp/rdz?k=v#f", "a-2", "file:///tmp/rdz.a-2?k=v#f"),
    ("file://localhost/tmp/rdz", "a-2", "file://localhost/tmp/rdz.a-2"), ("file:/tmp/rdz", "a-2", "file:///tmp/rdz.a-2"),
    ("FILE:///tmp/rdz", "a-2", "file:///tmp/rdz.a-2"), ("file:///tmp/", "a-2", "file:///tmp/"), ("file://", "a-2", "file://"),
    ("file:///tmp/rdz", None, "file:///tmp/rdz"), ("file:///tmp/rdz", "", "file:///tmp/rdz"), ("tcp://h:29500", "a-2", "tcp://h:29500"), ("env://", "a-2", "env://"),
])
def test_join_scopes_file_rendezvous(monkeypatch: pytest.MonkeyPatch, rdz: str, gen: str | None, exp: str) -> None:
    seen: list[str] = []
    monkeypatch.delenv(RENDEZVOUS_GEN_ENV, raising=False) if gen is None else monkeypatch.setenv(RENDEZVOUS_GEN_ENV, gen)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", lambda **kw: seen.append(kw["init_method"]))
    assert join(2, 0, rdz, "gloo", 10.0).size == 2 and seen == [exp]
    if rdz == "file:///tmp/rdz" and gen == "a-2":
        for attr, val in (("is_initialized", True), ("get_world_size", 2), ("get_rank", 1)):
            monkeypatch.setattr(dist, attr, lambda v=val: v)
        assert join(2, 1, rdz, "gloo", 10.0).rank == 1 and seen == [exp]

@pytest.mark.covers(edges=("ctrl", "state"), ladder=(2, 4, 5), kinds=("state", "framework"))
def test_gloo_lifecycle_growth_rebuild_reload_shrink_and_refit_fence(tmp_path: Path) -> None:
    async def main() -> None:
        adopt_descendants()
        ws, rdz, env, zctx = tmp_path / "ws", f"file://{tmp_path / 'rdz'}", {"TRIAL": str(tmp_path)}, zmq.asyncio.Context()
        shutil.copytree(REPO / "engine", ws / "engine", ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
        write_tree(ws / "engine", {"probe/__init__.py": "", "probe/unit.toml": PROBE_TOML, "probe/unit.py": PROBE_PY})
        topo = lambda n: Topology([HostSpec(HOST, ADDRESS, str(tmp_path / "snaps"), gpus=[0] * n)], Mesh({"tp": n}), [RankPlacement(i, HOST, 0) for i in range(n)], [RoleSpec("worker", [UnitId("worker.comm"), UnitId("probe")], per_rank=True, env=env, platform="torch_eager")])
        cp = ControlPlane(zctx, host=HOST, bind=ADDRESS, state_dir=tmp_path / "ctrl")
        await cp.start()
        files, sub = (lambda: dict[str, str | None](ingest(cp.blobs, ws))), (lambda **kw: cp.coord.submit(ChangeSet(cp.coord.identity, **kw)))
        async def wait(n: int, v: int, val: int = 0) -> list[dict[str, object]]:
            pids, fs = [cp.sup.local_pid(ProcId(HOST, "worker", i)) for i in range(n)], [tmp_path / f"r{i}.json" for i in range(n)]
            async with asyncio.timeout(20):
                while True:
                    rows = [json.loads(f.read_text()) for f in fs] if all(p is not None for p in pids) and all(f.is_file() for f in fs) else []
                    if rows and [r["pid"] for r in rows] == pids and all(r["v"] == v and r["n"] == n and r["val"] == val for r in rows):
                        return rows
                    await asyncio.sleep(0.025)
        with (tmp_path / "agent.log").open("wb") as log:
            agent = await asyncio.create_subprocess_exec(sys.executable, "-m", "core.nodeagent", "--host", HOST, "--address", ADDRESS, "--supervisor", cp.address, "--root", str(tmp_path / "snaps"), "--run-root", str(tmp_path / "w"), "--platform", json.dumps({"name": "gloo"}), env={**os.environ, "PYTHONPATH": str(REPO / "engine")}, start_new_session=True, stdout=log, stderr=asyncio.subprocess.STDOUT)
        try:
            (await cp.sup.wait_for_hosts([HOST], 15)).unwrap()
            assert (await cp.boot(ingest(cp.blobs, ws), topo(1), {"comm.size": 1, "comm.rendezvous": rdz, "comm.device_backend": "gloo"})).unwrap().status == "committed" and await wait(1, 1)
            assert (await sub(topology=topo(2), config={"comm.size": 2})).status == "committed"  # 1->2 growth + file:// _rebuild()
            r_g, reb = await wait(2, 1), await sub(state=[StateRequest(UnitId("probe"), "fail_exec", {"boom": True})], state_only=True)
            r_b = await wait(2, 1)
            assert r_g[0]["gen"] == r_g[1]["gen"] and r_g[0]["gen"] and reb.status == "aborted" and not cp.coord.recovery_required and any(d.code == "change.group_restored" for d in reb.diagnostics) and {r["pid"] for r in r_g}.isdisjoint({r["pid"] for r in r_b}) and r_b[0]["gen"] != r_g[0]["gen"] and cp.coord.manifest.config["comm.rendezvous"] == rdz
            (ws / "engine/worker/comm/unit.toml").write_text((ws / "engine/worker/comm/unit.toml").read_text().replace("at start and in a step", "during group init"))
            (ws / "engine/probe/unit.py").write_text(PROBE_PY.replace("VERSION = 1", "VERSION = 2"))
            assert (await sub(files=files())).status == "committed"  # worker.comm + probe reload retains Group
            r_r = await wait(2, 2)
            assert [r["pid"] for r in r_r] == [r["pid"] for r in r_b] and [r["c"] for r in r_r] == [2, 2] and all(next(u for u in cp.sup.procs[ProcId(HOST, "worker", i)].units if u.unit == "worker.comm").generation == 2 for i in range(2))
            cp.coord.faults.add("after_execute")  # 2->1 shrink: post-Execute abort (_rebuild via was_grouped) + commit
            post, r_p = await sub(topology=topo(1), config={"comm.size": 1}), await wait(2, 2)
            assert post.status == "aborted" and any(d.code == "change.group_restored" for d in post.diagnostics) and {r["pid"] for r in r_p}.isdisjoint({r["pid"] for r in r_r}) and r_p[0]["gen"] != r_r[0]["gen"]
            assert (await sub(topology=topo(1), config={"comm.size": 1})).status == "committed" and cp.sup.procs[ProcId(HOST, "worker", 0)].spec.plan.collective is False
            r1 = await wait(1, 2)
            refit = await sub(state=[StateRequest(UnitId("probe"), "set_val", {"val": 7})], state_only=True)  # refit retention + fail-closed _rebuild()
            (ws / "engine/probe/unit.py").write_text(PROBE_PY.replace("VERSION = 1", "VERSION = 3"))
            assert refit.status == "committed" and refit.state_version == 1 and [r["pid"] for r in await wait(1, 2, 7)] == [r["pid"] for r in r1] and (await sub(files=files())).status == "committed" and [r["pid"] for r in await wait(1, 3, 7)] == [r["pid"] for r in r1] and cp.coord._unpersisted
            cp.coord.faults.add("after_execute")
            fenced = await sub(topology=topo(2), config={"comm.size": 2})
            assert fenced.status == "failed" and cp.coord.recovery_required and cp.coord.fatal.is_set() and any(d.code == "change.state_lost_on_rebuild" for d in fenced.diagnostics) and all(s.state != "RUNNING" for s in cp.sup.status())
        finally:
            await cp.sup.terminate_all()
            cp.close()
            if agent.returncode is None:
                os.killpg(agent.pid, signal.SIGKILL)
            await agent.wait()
            zctx.destroy(linger=0)
    asyncio.run(main())
