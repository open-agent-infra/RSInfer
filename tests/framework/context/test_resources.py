"""Resource transfer across hot changes, including rollback after a local successful execute."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from core.common.ids import Identity
from core.common.result import Failed
from core.context.resources import Resources, native_handle
from tests.framework.support import PROC, events, spec
from unit.runtime import ProcessPlan, ReloadPlan, UnitRuntime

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
