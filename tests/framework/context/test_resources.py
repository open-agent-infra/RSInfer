"""Resource transfer across hot changes, including rollback after a local successful execute."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.change.protocol import Abort, Drain, Prepare
from core.change.types import ActionPlan, ProcActions, UnitAction
from core.common.ids import Identity, InstanceId, UnitId
from core.common.messages import Envelope
from core.common.result import Failed
from core.context.resources import ResourceKind, Resources, native_handle
from platforms.fake import FakePlatform
from tests.framework.change.harness import OLD, Harness, harness as harness
from tests.framework.support import PROC, events, spec, write_tree
from unit.runtime import ProcessPlan, ReloadPlan, UnitRuntime
from unit.runtime.host import ProcessHost, ProcSpec

SOURCE = """
from core.context.resources import ResourceKind
from tests.framework.support import events


class Unit:
    def __init__(self, ctx, config):
        self.buf = ctx.retain("table", (0, "fp8", SIZE), bytearray,
                              lambda buf: events.append(("free", str(SIZE))))
        for kind in (ResourceKind.DESCRIPTOR, ResourceKind.GRAPH, ResourceKind.HANDLE):
            ctx.retire(kind.name, lambda k=kind: events.append((k.name, str(SIZE))), kind)
        if FAIL:
            raise RuntimeError("candidate allocation failed")
        ctx.provide("test.lease@1", self.buf)
"""


def test_reload_handoff_and_reverse_after_remote_failure(
    pkg: str, snapshot: Callable[[str, dict[str, str]], Path],
) -> None:
    def code(tag: str, size: int, fail: bool = False) -> str:
        source = SOURCE.replace("SIZE", str(size)).replace("FAIL", str(fail))
        return str(snapshot(tag, {f"{pkg}/unit.py": source}))

    rt = UnitRuntime(PROC)
    one = spec(pkg, f"{pkg}.unit:Unit", provides=["test.lease@1"])
    rt.load_process_plan(ProcessPlan(PROC, Identity("first"), [one], code_root=code("a", 2))).unwrap()
    def buffer() -> bytearray:
        instance: Any = rt.instance(pkg)
        return instance.buf

    original = buffer()
    assert original is not None
    events.clear()
    plan = ReloadPlan([f"{pkg}.unit"], [one], new_code_root=code("b", 4))
    reverse = rt.reverse_plan(plan)
    rt.resources.begin(7)
    rt.reload(plan).unwrap()
    assert buffer() is not original and not events
    rt.reload(reverse).unwrap()
    assert not events and buffer() is original
    rt.resources.finish(7)
    assert [k for k, _ in events] == ["GRAPH", "GRAPH", "DESCRIPTOR", "DESCRIPTOR", "HANDLE", "HANDLE", "free"]
    assert events[-1] == ("free", "4")

    events.clear()
    failed = rt.reload(ReloadPlan([f"{pkg}.unit"], [one], new_code_root=code("bad", 8, True)))
    assert isinstance(failed, Failed) and buffer() is original
    assert events[-1] == ("free", "8")
    events.clear()
    rt.resources.begin(8)
    rt.reload(ReloadPlan([f"{pkg}.unit"], [one], new_code_root=code("c", 2))).unwrap()
    assert buffer() is original and not events
    rt.resources.finish(8)
    assert [k for k, _ in events] == ["GRAPH", "DESCRIPTOR", "HANDLE"]
    rt.unload_all().unwrap()
    assert events.count(("free", "2")) == 1
    assert not [d for d in rt.diagnostics if d.code == "unit.leak"]


def test_failed_deregistration_pins_backing_and_blocks_reuse(
    pkg: str, snapshot: Callable[[str, dict[str, str]], Path],
) -> None:
    source = SOURCE.replace("SIZE", "8").replace("FAIL", "False").replace(
        '        ctx.provide("test.lease@1", self.buf)',
        '        ctx.retire("mr", lambda: 1 / 0, ResourceKind.HANDLE)')
    rt = UnitRuntime(PROC)
    one = spec(pkg, f"{pkg}.unit:Unit")
    root = snapshot("a", {f"{pkg}/unit.py": source})
    rt.load_process_plan(ProcessPlan(PROC, Identity("a"), [one], code_root=str(root))).unwrap()
    events.clear()
    result = rt.unload_all()
    assert isinstance(result, Failed) and result.has_code("escalate.restart_process")
    assert not any(kind == "free" for kind, _ in events)
    with pytest.raises(RuntimeError, match="still open"):
        rt.resources.begin(12)


def test_native_handle_is_process_scoped_and_budgeted() -> None:
    resources = Resources(None)
    resources.native_limit = 1
    with resources.bind():
        first = native_handle("code", object)
        assert first is native_handle("code", object)
        with pytest.raises(RuntimeError, match="restart"):
            native_handle("other", object)
    with Resources(None).bind():
        assert native_handle("code", object) is not first


_HDR = "from core.context.resources import ResourceKind\nfrom tests.framework.support import events\n"


@pytest.mark.covers(edges=("state", "call"), ladder=(2,), kinds=("state", "logic"))
def test_retired_backing_reclaimed_across_reload_reverse_and_rollback(
    pkg: str, snapshot: Callable[[str, dict[str, str]], Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def code(tag: str, fail_c: bool = False) -> str:
        return str(snapshot(tag, {
            f"{pkg}/comm.py": _HDR + f'class Comm:\n    def __init__(self, ctx, config):\n        self.h = ctx.retain("comm", ("nccl", 0), object, lambda _: events.append(("free_comm", "{tag}")), kind=ResourceKind.HANDLE)\n        ctx.provide("comm@1", self.h)\n',
            f"{pkg}/w.py": _HDR + (
                f'class Weights:\n    def __init__(self, ctx, config):\n        self.buf = ctx.platform.alloc(96, 0)\n'
                f'        ctx.retire("w", lambda b=self.buf: (events.append(("free_w", "{tag}")), ctx.platform.free(b)), ResourceKind.BACKING)\n        ctx.provide("w@1", self.buf)\n'
                f'class Consumer:\n    def __init__(self, ctx, config):\n        ctx.use("w@1"); ctx.use("comm@1")\n'
                f'        self.cache = ctx.retain("kv", ("kv", 0), object, lambda _: events.append(("free_kv", "{tag}")))\n'
                f'        ctx.retire("g", lambda: events.append(("close_g", "{tag}")), ResourceKind.GRAPH)\n        if {fail_c}: raise RuntimeError("boom")\n'
            ),
        }))

    plat = FakePlatform(total_bytes=160)
    monkeypatch.setattr(plat, "synchronize", lambda d: (FakePlatform.synchronize(plat, d), events.append(("sync", str(d)))))
    rt = UnitRuntime(PROC, platform=plat)
    comm, weights = spec(f"{pkg}.comm", f"{pkg}.comm:Comm", provides=["comm@1"]), spec(f"{pkg}.w", f"{pkg}.w:Weights", provides=["w@1"])
    consumer = spec(f"{pkg}.c", f"{pkg}.w:Consumer", requires=["w@1", "comm@1"])
    rt.load_process_plan(ProcessPlan(PROC, Identity("v1"), [comm, weights, consumer], code_root=code("v1"))).unwrap()
    orig_comm, orig_kv = getattr(rt.instance(comm.id), "h"), getattr(rt.instance(consumer.id), "cache")
    assert plat.used() == 96

    events.clear()
    plan = ReloadPlan([f"{pkg}.w"], [weights], new_code_root=code("v2"))
    reverse = rt.reverse_plan(plan)
    rt.resources.begin(1)
    rt.reload(plan).unwrap()
    assert events == [("sync", "0"), ("close_g", "v1"), ("free_w", "v1")] and plat.used() == 96 and rt.resources.pending == 1
    assert getattr(rt.instance(comm.id), "h") is orig_comm and getattr(rt.instance(consumer.id), "cache") is orig_kv
    events.clear()
    rt.reload(reverse).unwrap()
    assert events == [("sync", "0"), ("close_g", "v2"), ("free_w", "v2")] and plat.used() == 96 and rt.resources.pending == 1
    rt.resources.finish(1)

    events.clear()
    failed = rt.reload(ReloadPlan([f"{pkg}.w"], [weights], new_code_root=code("bad", fail_c=True)))
    assert isinstance(failed, Failed) and failed.has_code("unit.rolled_back") and plat.used() == 96
    assert events == [("sync", "0"), ("close_g", "v1"), ("free_w", "v1"), ("sync", "0"), ("close_g", "bad"), ("free_w", "bad")]
    assert getattr(rt.instance(comm.id), "h") is orig_comm and getattr(rt.instance(consumer.id), "cache") is orig_kv
    rt.unload_all().unwrap()
    assert plat.used() == 0


@pytest.mark.covers(edges=("state",), ladder=(2,), kinds=("state", "framework"))
@pytest.mark.parametrize("kind", [ResourceKind.HANDLE, ResourceKind.DESCRIPTOR, ResourceKind.GRAPH])
def test_higher_kind_retained_or_staged_defers_retired_backing(kind: ResourceKind) -> None:
    res, log = Resources(None), []
    a, b, s = InstanceId(PROC, UnitId("a"), 1), InstanceId(PROC, UnitId("b"), 1), InstanceId(PROC, UnitId("s"), 1)
    res.begin(1)
    _, rel_h = res.retain(a, "h", "k", object, lambda _: log.append("retained"), kind)
    assert rel_h is not None
    rel_h(); res.retire(b, "b", lambda: log.append("backing"), ResourceKind.BACKING)()
    assert not res.release_retired() and not log
    res.finish(1)
    assert log == ["retained", "backing"]

    log.clear(); res.begin(2)
    rel_s = res.retire(s, "sh", lambda: log.append("staged"), kind)
    res.retire(b, "b", lambda: log.append("backing"), ResourceKind.BACKING)()
    assert not res.release_retired(staged={"s"}) and not log
    rel_s()
    assert res.release_retired() and log == ["staged", "backing"]
    res.finish(2)


def _dereg_code(pkg: str, snapshot: Callable[[str, dict[str, str]], Path], tag: str,
                break_mr: bool = False, fail_c: bool = False) -> str:
    return str(snapshot(tag, {
        f"{pkg}/u.py": _HDR + (
            f'class Store:\n    def __init__(self, ctx, config):\n        ctx.retire("b", lambda: events.append(("free", "{tag}")), ResourceKind.BACKING)\n'
            f'        ctx.retire("mr", lambda: (events.append(("mr", "{tag}")), 1 / 0) if {break_mr} else None, ResourceKind.HANDLE)\n        ctx.provide("s@1", "{tag}")\n'
            f'class Client:\n    def __init__(self, ctx, config):\n        ctx.use("s@1")\n        if {fail_c}: raise RuntimeError("boom")\n'
        ),
        f"{pkg}_n/u.py": 'class Added:\n    def __init__(self, ctx, config): ctx.use("s@1")\n',
    }))


@pytest.mark.covers(edges=("state",), ladder=(2, 5), kinds=("state", "framework"))
def test_failed_deregistration_during_reclaim_pins_backing_and_fences(
    pkg: str, snapshot: Callable[[str, dict[str, str]], Path],
) -> None:
    s, c = spec(f"{pkg}.s", f"{pkg}.u:Store", provides=["s@1"]), spec(f"{pkg}.c", f"{pkg}.u:Client", requires=["s@1"])
    for mode in ("forward", "rollback"):
        rt = UnitRuntime(PROC)
        rt.load_process_plan(ProcessPlan(PROC, Identity("v1"), [s, c], code_root=_dereg_code(pkg, snapshot, f"{mode}_v1", mode == "forward"))).unwrap()
        events.clear()
        res = rt.reload(ReloadPlan([f"{pkg}.u"], [s, c], new_code_root=_dereg_code(pkg, snapshot, f"{mode}_v2", mode == "rollback", mode == "rollback")))
        assert isinstance(res, Failed) and rt.resources.failed
        assert len([d for d in res.diagnostics if d.code == "escalate.restart_process"]) == 1
        assert not any(k == "free" and t.endswith("v1" if mode == "forward" else "v2") for k, t in events)
        before = list(events)
        with pytest.raises(ZeroDivisionError): rt.resources.release_retired()
        with pytest.raises(ZeroDivisionError): rt.resources.finish(0)
        assert events == before
        with pytest.raises(RuntimeError, match="still open"): rt.resources.begin(9)


@pytest.mark.covers(edges=("ctrl", "state"), ladder=(2, 5), kinds=("state", "framework"))
@pytest.mark.parametrize("mode", ["forward", "rollback"])
@pytest.mark.parametrize("with_staged", [False, True])
def test_coordinator_execute_deregistration_failure_reports_single_restart(
    harness: Harness, pkg: str, snapshot: Callable[[str, dict[str, str]], Path], mode: str, with_staged: bool,
) -> None:
    host = harness.hosts[harness.target]
    s, c = spec(f"{pkg}.s", f"{pkg}.u:Store", provides=["s@1"]), spec(f"{pkg}.c", f"{pkg}.u:Client", requires=["s@1"])
    host.runtime.load_process_plan(ProcessPlan(harness.target, OLD, [s, c], code_root=_dereg_code(pkg, snapshot, f"{mode}_v1", mode == "forward"))).unwrap()
    stage = [spec(f"{pkg}.n", f"{pkg}_n.u:Added", requires=["s@1"])] if with_staged else []
    if with_staged:
        orig_prep = host.handlers[Prepare]
        def _prep(env: Any, msg: Any) -> Any:
            r = orig_prep(env, msg)
            while host.participant.change is not None and host.participant.change.phase == "preparing": host.participant.tick()
            return r
        host.handlers[Prepare] = _prep
    plan = ReloadPlan([f"{pkg}.u"], [s, c], units_to_add=stage, new_code_root=_dereg_code(pkg, snapshot, f"{mode}_v2", mode == "rollback", mode == "rollback"))
    harness.action_plan = ActionPlan(procs=[ProcActions(harness.target, stage=stage, reload=plan)])
    events.clear()
    tag = f"{mode}_{'v1' if mode == 'forward' else 'v2'}"

    async def main() -> None:
        await harness.coord.start()
        res = await harness.submit()
        codes = [d.code for d in res.diagnostics]
        assert res.status == "failed" and harness.coord.recovery_required and host.paused
        assert codes.count("escalate.restart_process") == 1 and "change.abort_failed" not in codes
        assert events.count(("mr", tag)) == 1 and not any(k == "free" and t == tag for k, t in events)
        assert isinstance(await harness.call(harness.target, Abort(res.change_id)), Failed)

    asyncio.run(main())


@pytest.mark.covers(edges=("ctrl", "state"), ladder=(2, 5), kinds=("state", "framework"))
def test_discard_staged_reclaims_backing_and_propagates_failure_to_participant(
    pkg: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    d_src = 'from tests.framework.support import events\nclass Drainer:\n    def __init__(self, ctx, config):\n        class H:\n            def start_drain(self, args): pass\n            def drained(self): return True\n            def commit(self): pass\n            def abort(self): events.append(("drain_abort", "ok"))\n        ctx.on_action("drain", H())\n'
    s_tpl = _HDR + 'class Staged:\n    def __init__(self, ctx, config):\n        ctx.retire("b", lambda: events.append(("free", "s")), ResourceKind.BACKING)\n        ctx.retire("h", lambda: (events.append(("h", "s")), 1 / 0) if {bad} else events.append(("h", "s")), ResourceKind.HANDLE)\n'
    r1 = write_tree(tmp_path / "v1" / "engine", {f"{pkg}_d/u.py": d_src})
    r2 = write_tree(tmp_path / "v2" / "engine", {f"{pkg}_d/u.py": d_src, f"{pkg}_ok/u.py": s_tpl.format(bad=False), f"{pkg}_bad/u.py": s_tpl.format(bad=True)})
    drainer, ok_s, bad_s = spec(f"{pkg}.d", f"{pkg}_d.u:Drainer"), spec(f"{pkg}.ok", f"{pkg}_ok.u:Staged"), spec(f"{pkg}.bad", f"{pkg}_bad.u:Staged")
    plan = ProcessPlan(PROC, Identity("v1"), [drainer], code_root=str(r1))
    host = ProcessHost(ProcSpec(PROC, Identity("v1"), plan, "tcp://127.0.0.1:1", "127.0.0.1"))
    monkeypatch.setattr(host.rpc, "defer", lambda: SimpleNamespace(resolve=lambda _: None))
    try:
        rt = host.runtime
        rt.load_process_plan(plan).unwrap()
        rt.resources.begin(1); rt.stage_new_units([ok_s], code_root=str(r2)).unwrap()
        events.clear(); rt.discard_staged().unwrap()
        assert events == [("h", "s"), ("free", "s")] and rt.resources.pending == 1
        rt.resources.finish(1)

        p, env = host.participant, Envelope("test", host.me, 0, b"")
        p.on_prepare(env, Prepare(2, Identity("v2"), ProcActions(PROC, stage=[bad_s], drain=[UnitAction(drainer.id, "drain")]), 60.0))
        while p.change is not None and p.change.phase == "preparing": p.tick()
        p.on_drain(env, Drain(2, 5.0)); events.clear()
        res = p.on_abort(env, Abort(2))
        assert isinstance(res, Failed) and res.has_code("escalate.restart_process")
        assert events == [("h", "s"), ("drain_abort", "ok")] and host.paused and rt.resources.pending == 2
    finally:
        host.shutdown()
