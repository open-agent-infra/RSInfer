"""A unit's build step (``[unit] build``, change.md §4.6): run while the engine serves, before
anything pauses, in a process of its own from the change's code; its failure fails the change
before the pause."""

from __future__ import annotations

import asyncio
import os
import signal
import time
from pathlib import Path
from typing import Any

import msgspec
import pytest

from core.change.coordinator import PlanInput
from core.change.types import ActionPlan, ProcActions
from tests.framework.change.engine import ALL, SCHED, W1, engine, run, wait_until
from tests.framework.cluster.harness import ALL_ROLES
from tests.framework.support import spec
from unit.runtime import ReloadPlan

BUILT = spec("toyc.versioned", "toyc.versioned:Versioned", process=ALL_ROLES, reads=["toyc.log_dir"],
             build="toyc.builder:make")


def reload_with_build(inp: PlanInput) -> ActionPlan:
    return ActionPlan(procs=[ProcActions(p, reload=ReloadPlan(changed_modules=["toyc.versioned"],
                                                              units_to_reload=[BUILT]), leads_epochs=p == SCHED)
                             for p in ALL])


def builds(log: Path) -> list[str]:
    return log.read_text().splitlines() if log.exists() else []


def test_a_build_step_runs_from_the_new_code_while_the_old_version_serves(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "builds.log"
    monkeypatch.setenv("TOYC_BUILD_LOG", str(log))
    monkeypatch.setenv("TOYC_BUILD_S", "1.5")

    async def main() -> None:
        async with engine(tmp_path / "engine") as e:
            e.planner.script = reload_with_build
            change = asyncio.ensure_future(e.coord.submit(e.code_change()))
            await asyncio.sleep(0.5)  # the steps run (1.5 s each, all processes at once)
            assert not change.done() and not builds(log)
            for p in ALL:  # the old version serves meanwhile, nothing is paused
                st = await e.status(p)
                assert not st.paused and e.versioned(p) == "versioned v1"
                assert await e.epochs_advance(p)
            r = await change
            assert r.status == "committed", r.diagnostics
            assert r.new_identity is not None
            lines = builds(log)
            assert len(lines) == len(ALL), lines  # one per process that reloads the unit
            assert all(r.new_identity in line for line in lines), lines  # from the change's snapshot
            for p in ALL:
                assert e.versioned(p) == "versioned v2"
                assert any("build step toyc.builder:make done" in line for line in e.c.output_of(p)), p
            assert r.timings["prepare"] >= 1.5

    run(main())


def test_a_failing_build_step_fails_the_change_before_anything_paused(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "builds.log"
    monkeypatch.setenv("TOYC_BUILD_LOG", str(log))
    monkeypatch.setenv("TOYC_BUILD_FAIL", "1")

    async def main() -> None:
        async with engine(tmp_path / "engine") as e:
            old = e.coord.identity
            e.planner.script = reload_with_build
            r = await e.coord.submit(e.code_change())
            assert r.status == "aborted", r
            codes = {d.code for d in r.diagnostics}
            assert "change.build_failed" in codes, r.diagnostics
            reason = next(d.reason for d in r.diagnostics if d.code == "change.build_failed")
            assert "toyc.versioned" in reason and "exited with 3" in reason, reason
            assert any(str(p) in reason for p in ALL), reason
            assert "toyc.builder: intentional failure on build" in reason, reason
            assert "pause" not in r.timings, r.timings  # it never got that far
            assert e.coord.identity == old
            for p in ALL:
                st = await e.status(p)
                assert st.identity == old and not st.paused and e.versioned(p) == "versioned v1"
                assert await e.epochs_advance(p)
            assert builds(log)  # the steps did run

    run(main())


def test_tail_build_log_preserves_single_long_line() -> None:
    import tempfile
    from core.change.participant import _tail_build_log  # pyright: ignore[reportPrivateUsage]

    with tempfile.TemporaryFile(mode="w+b") as log:
        log.write(b"prefix\n" + b"X" * 5000 + b"FINAL_ERR\n")
        log.flush()
        tail = _tail_build_log(log, max_bytes=4096)
        assert tail.endswith("FINAL_ERR") and len(tail) > 1000


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] != "Z"
    except (FileNotFoundError, IndexError):
        return False


def test_an_undone_build_step_leaves_no_compiler_and_no_lock_and_the_source_builds_again(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The change fails while the step builds (here: past ``change.prepare_timeout_s``). Before,
    the undo SIGKILLed the step's process alone: the compilers it started went on, and its lock on
    the build directory stayed, so every later build of the source waited on it (Codex's review of
    #55). Now the step's whole session gets SIGTERM, its ``finally`` deletes the lock, and what does
    not stop on SIGTERM is killed: the session, not the step's process group, since ninja runs each
    compiler in a group of its own (seen on the 4090 D: an ``nvcc`` went on after the undo)."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "compile_s").write_text("60")
    monkeypatch.setenv("TOYC_BUILD_LOG", str(tmp_path / "builds.log"))
    monkeypatch.setenv("TOYC_BUILD_WORK", str(work))

    def compilers() -> list[int]:
        return [int(x) for x in (work / "pids").read_text().split()] if (work / "pids").exists() else []

    async def main() -> None:
        async with engine(tmp_path / "engine", prepare_timeout_s=4.0) as e:
            old = e.coord.identity
            e.planner.script = reload_with_build
            r = await e.coord.submit(e.code_change())
            assert r.status == "aborted" and e.coord.identity == old, r
            started = compilers()
            assert len(started) == 2, started  # one step compiled (ninja, nvcc), the others waited on the lock
            deadline = time.monotonic() + 10
            while any(alive(p) for p in started) and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
            assert not [p for p in started if alive(p)]
            assert not (work / "lock").exists()
            for p in ALL:
                st = await e.status(p)
                assert st.identity == old and not st.paused and e.versioned(p) == "versioned v1"

            (work / "compile_s").write_text("0.2")
            e.coord.tun = msgspec.structs.replace(e.coord.tun, prepare_timeout_s=30.0)
            r = await e.coord.submit(e.code_change())
            assert r.status == "committed", r.diagnostics
            assert all(e.versioned(p) == "versioned v2" for p in ALL)

    run(main())


def test_killing_build_leader_reaps_orphans_in_separate_process_groups(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "compile_s").write_text("60")
    monkeypatch.setenv("TOYC_BUILD_WORK", str(work))
    monkeypatch.setenv("TOYC_BUILD_LOG", str(tmp_path / "builds.log"))
    pids = work / "pids"

    async def main() -> None:
        async with engine(tmp_path / "engine", prepare_timeout_s=10) as e:
            e.planner.script = lambda inp: ActionPlan(procs=[p for p in reload_with_build(inp).procs if p.proc == W1])
            change = asyncio.ensure_future(e.coord.submit(e.code_change()))
            await wait_until(lambda: pids.exists() and len(pids.read_text().split()) == 2)
            ninja, compiler = map(int, pids.read_text().split())
            sid = os.getsid(ninja)
            assert sid == os.getsid(compiler) and sid != os.getsid(0)
            assert os.getpgid(ninja) != os.getpgid(compiler)
            os.kill(sid, signal.SIGKILL)
            result = await change
            assert result.status == "aborted" and "pause" not in result.timings
            assert not any(Path(f"/proc/{pid}").exists() for pid in (sid, ninja, compiler))
            assert await e.epochs_advance(W1)

    run(main())


def test_a_build_step_whose_process_was_killed_takes_its_compilers_with_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SIGKILL to the process whose step compiles: nobody is left to stop the step's session from
    outside. Before, the step got SIGTERM from the kernel, let its lock go and killed the ``ninja``
    it waited for, and that was all: the compiler ``ninja`` had started went on, beside the next
    build of the same source (Codex's second review of #55). Now a step whose process is gone ends
    the rest of its session itself."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "compile_s").write_text("60")
    monkeypatch.setenv("TOYC_BUILD_LOG", str(tmp_path / "builds.log"))
    monkeypatch.setenv("TOYC_BUILD_WORK", str(work))

    def compilers() -> list[int]:
        return [int(x) for x in (work / "pids").read_text().split()] if (work / "pids").exists() else []

    async def main() -> None:
        async with engine(tmp_path / "engine", procs={"change.build_stop_grace_s": 1.0}, prepare_timeout_s=6.0) as e:
            e.planner.script = reload_with_build
            change = asyncio.ensure_future(e.coord.submit(e.code_change()))
            await wait_until(lambda: len(compilers()) == 2)
            its = compilers()  # ninja and nvcc of the one step that compiles; the others wait on the lock
            host = int((work / "host").read_text())
            assert host in [e.c.sup.local_pid(p) for p in ALL]
            os.kill(host, signal.SIGKILL)
            await wait_until(lambda: not any(alive(p) for p in its), timeout=10)  # a 1 s grace: they ignore SIGTERM
            r = await change
            assert r.status != "committed", r
            # the other processes' steps, which got the lock meanwhile, were undone as before
            await wait_until(lambda: not any(alive(p) for p in compilers()), timeout=10)
            assert not (work / "lock").exists()

    run(main())


def test_a_change_without_build_steps_starts_no_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The other units' reloads, and every unit's load at a process's start, run no step."""
    log = tmp_path / "builds.log"
    monkeypatch.setenv("TOYC_BUILD_LOG", str(log))

    async def main() -> None:
        async with engine(tmp_path / "engine") as e:
            plain = msgspec.structs.replace(BUILT, manifest=msgspec.structs.replace(
                BUILT.manifest, unit=msgspec.structs.replace(BUILT.manifest.unit, build="")))

            def script(inp: PlanInput) -> ActionPlan:
                return ActionPlan(procs=[ProcActions(p, reload=ReloadPlan(changed_modules=["toyc.versioned"],
                                                                          units_to_reload=[plain]),
                                                     leads_epochs=p == SCHED) for p in ALL])

            e.planner.script = script
            r = await e.coord.submit(e.code_change())
            assert r.status == "committed", r.diagnostics
            assert not builds(log)
            assert e.versioned(W1) == "versioned v2"

    run(main())


def test_a_bad_build_entry_is_refused_by_the_manifest_check() -> None:
    from core.common.manifest import parse_manifest
    from core.common.result import Failed
    from tests.framework.support import manifest_toml

    bad = parse_manifest(manifest_toml("toyc.x", "toyc.x:X", build="not an entry"))
    assert isinstance(bad, Failed) and "bad build" in str(bad.diagnostics), bad


def test_build_steps_deduplicate_per_host_across_same_role_workers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Multiple same-role workers on one host share a single build step per host (Wave 1), while
    different hosts still build independently and all workers reload the new unit."""
    from core.change.config import ChangeTunables
    from core.change.coordinator import Coordinator
    from core.change.eventlog import EventLog
    from core.change.types import ChangeSet
    from tests.framework.change.engine import UNITS, Scripted
    from tests.framework.cluster.harness import VERSIONED_V2, build_tree, cluster, proc, role, topology

    log = tmp_path / "builds.log"
    monkeypatch.setenv("TOYC_BUILD_LOG", str(log))
    monkeypatch.setenv("TOYC_BUILD_S", "0.2")

    async def main() -> None:
        async with cluster(tmp_path / "cluster", ["host-a", "host-b"]) as c:
            planner = Scripted(c)
            coord = Coordinator(c.sup, EventLog(tmp_path / "events.sqlite", c.blobs), planner=planner,
                                tun=ChangeTunables(coordinator_timeout_s=30.0, drain_timeout_s=5.0))
            await coord.start()
            topo = topology(tmp_path / "cluster", ["host-a", "host-b"], ["host-a", "host-a", "host-b", "host-b"],
                            [role("sched", UNITS, hosts=["host-a"]), role("worker", UNITS)])
            started = await coord.startup(c.blobs.ingest_tree(build_tree(tmp_path / "cluster")), topo)
            assert started.status == "committed", started.diagnostics
            workers = [proc("host-a", "worker", 0), proc("host-a", "worker", 1),
                       proc("host-b", "worker", 2), proc("host-b", "worker", 3)]
            try:
                planner.script = lambda _inp: ActionPlan(procs=[
                    ProcActions(p, reload=ReloadPlan(changed_modules=["toyc.versioned"], units_to_reload=[BUILT]))
                    for p in workers
                ])
                h = c.blobs.put(VERSIONED_V2.encode())
                r = await coord.submit(ChangeSet(base=coord.identity, files={"engine/toyc/versioned.py": h}))
                assert r.status == "committed", r.diagnostics
                lines = builds(log)
                assert len(lines) == 2, lines  # one builder on host-a, one on host-b (not 4)
                for p in workers:
                    assert [ln for ln in c.log_of(p) if ln.startswith("versioned")][-1] == "versioned v2"
                ran_build = [p for p in workers if any("build step toyc.builder:make done" in ln for ln in c.output_of(p))]
                assert len(ran_build) == 2 and {p.host for p in ran_build} == {"host-a", "host-b"}
            finally:
                coord.close()
                await c.sup.stop_all()

    run(main())


def test_wave1_build_failure_aborts_before_preparing_delegated_peers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the elected builder fails in Wave 1, delegated same-host peers never run a build or
    pause, and the cluster stays healthy on the old identity."""
    from core.change.config import ChangeTunables
    from core.change.coordinator import Coordinator
    from core.change.eventlog import EventLog
    from core.change.types import ChangeSet
    from core.supervisor.protocol import ProcStatusReport, Status
    from tests.framework.change.engine import UNITS, Scripted
    from tests.framework.cluster.harness import VERSIONED_V2, build_tree, cluster, proc, role, topology

    log = tmp_path / "builds.log"
    monkeypatch.setenv("TOYC_BUILD_LOG", str(log))
    monkeypatch.setenv("TOYC_BUILD_FAIL", "1")

    async def main() -> None:
        async with cluster(tmp_path / "cluster", ["host-a"]) as c:
            planner = Scripted(c)
            coord = Coordinator(c.sup, EventLog(tmp_path / "events.sqlite", c.blobs), planner=planner,
                                tun=ChangeTunables(coordinator_timeout_s=30.0, drain_timeout_s=5.0))
            await coord.start()
            topo = topology(tmp_path / "cluster", ["host-a"], ["host-a", "host-a"], [role("worker", UNITS)])
            started = await coord.startup(c.blobs.ingest_tree(build_tree(tmp_path / "cluster")), topo)
            assert started.status == "committed", started.diagnostics
            workers = [proc("host-a", "worker", 0), proc("host-a", "worker", 1)]
            old = coord.identity
            try:
                planner.script = lambda _inp: ActionPlan(procs=[
                    ProcActions(p, reload=ReloadPlan(changed_modules=["toyc.versioned"], units_to_reload=[BUILT]))
                    for p in workers
                ])
                h = c.blobs.put(VERSIONED_V2.encode())
                r = await coord.submit(ChangeSet(base=coord.identity, files={"engine/toyc/versioned.py": h}))
                assert r.status == "aborted" and not coord.recovery_required, r
                assert any(d.code == "change.build_failed" for d in r.diagnostics)
                assert len(builds(log)) == 1  # only the Wave 1 builder ran
                for p in workers:
                    st = (await c.sup.call(p, Status())).unwrap()
                    assert isinstance(st, ProcStatusReport)
                    assert st.identity == old and not st.paused
                    assert [ln for ln in c.log_of(p) if ln.startswith("versioned")][-1] == "versioned v1"
            finally:
                coord.close()
                await c.sup.stop_all()

    run(main())


def test_plan_prepare_waves_respects_device_arch_and_env(tmp_path: Path) -> None:
    """Only peers with identical host, role, platform, non-device env, and device_arch deduplicate."""
    from types import SimpleNamespace

    from core.change.blobs import BlobStore
    from core.change.coordinator import Coordinator
    from core.change.eventlog import EventLog
    from core.common.ids import Identity, UnitId
    from core.supervisor.protocol import CheckIn, ProcSpec
    from tests.framework.cluster.harness import proc
    from unit.runtime.types import ProcessPlan

    def make_rec(p: object, *, env: dict[str, str], arch: str) -> Any:
        from core.common.ids import ProcId
        assert isinstance(p, ProcId)
        plan = ProcessPlan(p, Identity("v1"), [BUILT])
        ps = ProcSpec(p, Identity("v1"), plan, "unused", "127.0.0.1", env=env, platform="cuda_graph")
        ci = CheckIn(p, 1, Identity("v1"), {}, [], [], [], [], device_arch=arch)
        return SimpleNamespace(spec=ps, checkin=ci, units=[])

    w0 = proc("host-a", "worker", 0)
    w1 = proc("host-a", "worker", 1)
    w2 = proc("host-b", "worker", 2)
    pas = [ProcActions(p, reload=ReloadPlan(changed_modules=["toyc.versioned"], units_to_reload=[BUILT]))
           for p in (w0, w1, w2)]

    ev_log = EventLog(tmp_path / "ev.sqlite", BlobStore(tmp_path / "blobs"))

    def plan_waves(recs: dict[Any, Any]) -> tuple[list[Any], list[Any]]:
        sup = SimpleNamespace(procs=recs)
        coord = Coordinator(sup, ev_log, planner=SimpleNamespace())  # type: ignore[arg-type]
        return coord._plan_prepare_waves(pas)  # pyright: ignore[reportPrivateUsage]

    # Homogeneous same-host workers (differing only in CUDA_VISIBLE_DEVICES) deduplicate; other host stays Wave 1
    w1_res, w2_res = plan_waves({
        w0: make_rec(w0, env={"CUDA_VISIBLE_DEVICES": "0", "TORCH_EXTENSIONS_DIR": "/c"}, arch="cuda:100:148"),
        w1: make_rec(w1, env={"CUDA_VISIBLE_DEVICES": "1", "TORCH_EXTENSIONS_DIR": "/c"}, arch="cuda:100:148"),
        w2: make_rec(w2, env={"CUDA_VISIBLE_DEVICES": "0", "TORCH_EXTENSIONS_DIR": "/c"}, arch="cuda:100:148"),
    })
    assert [pa.proc for pa, _ in w1_res] == [w0, w2]
    assert [(pa.proc, skip) for pa, skip in w2_res] == [(w1, [UnitId("toyc.versioned")])]

    # Heterogeneous GPU arch on same host must NOT deduplicate
    w1_res, w2_res = plan_waves({
        w0: make_rec(w0, env={}, arch="cuda:89:128"),
        w1: make_rec(w1, env={}, arch="cuda:100:148"),
        w2: make_rec(w2, env={}, arch="cuda:100:148"),
    })
    assert [pa.proc for pa, _ in w1_res] == [w0, w1, w2] and w2_res == []

    # Different build cache dir in env must NOT deduplicate
    w1_res, w2_res = plan_waves({
        w0: make_rec(w0, env={"TORCH_EXTENSIONS_DIR": "/a"}, arch="cuda:100:148"),
        w1: make_rec(w1, env={"TORCH_EXTENSIONS_DIR": "/b"}, arch="cuda:100:148"),
        w2: make_rec(w2, env={"TORCH_EXTENSIONS_DIR": "/a"}, arch="cuda:100:148"),
    })
    assert [pa.proc for pa, _ in w1_res] == [w0, w1, w2] and w2_res == []

    # Invalid CUDA arch on one rank must NOT be hidden by a valid peer
    w1_res, w2_res = plan_waves({
        w0: make_rec(w0, env={}, arch="cuda:100:148"),
        w1: make_rec(w1, env={}, arch=f"cuda:invalid:{w1}"),
        w2: make_rec(w2, env={}, arch="cuda:100:148"),
    })
    assert [pa.proc for pa, _ in w1_res] == [w0, w1, w2] and w2_res == []
