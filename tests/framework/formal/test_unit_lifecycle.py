"""Observable load priorities, runtime binding edges and all sliced staging cut points."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import cast

from hypothesis import given, settings, strategies as st
import pytest

from core.common.ids import Identity, InstanceId
from core.common.result import Failed
from tests.framework.formal.replay import trace
from tests.framework.support import PROC, events, spec, write_tree
from unit.runtime import InstanceState, ProcessPlan, ReloadPlan, UnitRuntime
from unit.runtime.context import UnitContext
from unit.runtime.errors import StagingFailed, StaleServiceError

BODY = '''
from tests.framework.support import events

class Unit:
    def __init__(self, ctx, config):
        events.append((ctx._slot.state.value, ctx.id))
        self.generation = ctx.instance.generation
        self.uses = [ctx.use(name) for name in ctx.manifest.requires.services]
        self.optional = [ctx.get(name) for name in ctx.manifest.requires.optional]
        for name in ctx.manifest.provides.services:
            ctx.provide(name, self)
        ctx.effect(lambda: lambda: events.append((ctx._slot.state.value, ctx.id)))
'''


class DynamicNode:
    def __init__(self, ctx: UnitContext, config: object) -> None:
        self.ctx = ctx
        ctx.provide(f"{ctx.id}@1", self)
        events.append(("load", ctx.id))


@pytest.mark.covers(edges=("call",), ladder=(2,), kinds=("logic",))
@settings(max_examples=32, deadline=None)
@given(st.sets(st.sampled_from([(u, v) for u in "abcd" for v in "abcd" if u < v])),
       st.sets(st.sampled_from(list("abcd")), min_size=1))
def test_post_load_lookups_define_the_unload_cut(edges: set[tuple[str, str]], targets: set[str]) -> None:
    # Everyone declares every optional edge to larger ids. Only actual lookups count.
    rt = UnitRuntime(PROC)
    nodes = [spec(u, f"{__name__}:DynamicNode", provides=[f"{u}@1"],
                  optional=[f"{v}@1" for v in "abcd" if u < v]) for u in "abcd"]
    events.clear()
    rt.load_process_plan(ProcessPlan(PROC, Identity("v1"), nodes)).unwrap()
    for u, v in edges:
        node = cast(DynamicNode, rt.instance(u))
        assert node.ctx.get(f"{v}@1") is not None
    cut = set(targets)
    for _ in nodes:
        cut |= {u for u, v in edges if v in cut}
    plan = ReloadPlan(units_to_reload=[s for s in nodes if s.id in targets])
    assert rt.units_touched_by(plan) == cut
    order = [str(s.id) for s in rt._unload_order(rt._slots[n.id] for n in plan.units_to_reload)]
    assert set(order) == cut and len(order) == len(cut)
    assert all(order.index(u) < order.index(v) for u, v in edges if v in cut)
    rt.unload_all().unwrap()


def test_graph_capture_waits_for_independent_registrations() -> None:
    rt = UnitRuntime(PROC)
    nodes = [spec(u, f"{__name__}:DynamicNode", provides=[f"{u}@1"],
                  capabilities=f"captures_graph = {str(u == 'a').lower()}") for u in "abc"]
    events.clear()
    rt.load_process_plan(ProcessPlan(PROC, Identity("v1"), nodes)).unwrap()
    assert events == [("load", u) for u in "bca"]
    rt.unload_all().unwrap()


@pytest.mark.covers(edges=("call", "ctrl"), ladder=(2,), kinds=("logic",))
@pytest.mark.parametrize("failure", [False, True])
def test_priority_dynamic_closure_and_partial_load(tmp_path: Path, pkg: str, failure: bool) -> None:
    rt = UnitRuntime(PROC)
    files = {f"{pkg}/{n}.py": BODY for n in "abc"}
    if failure:
        files[f"{pkg}/c.py"] += "        raise RuntimeError('after provide')\n"
    root = write_tree(tmp_path / "base", files)
    capture = spec("a", f"{pkg}.a:Unit", capabilities="captures_graph = true", optional=["b@1"])
    user = spec("b", f"{pkg}.b:Unit", requires=["c@1"], provides=["b@1"])
    provider = spec("c", f"{pkg}.c:Unit", provides=["c@1"])
    events.clear()
    try:
        result = rt.load_process_plan(ProcessPlan(PROC, Identity("v1"), [capture, user, provider], code_root=str(root)))
        if failure:
            assert isinstance(result, Failed)
            assert rt.snapshot().states() == {"c": InstanceState.FAILED, "b": InstanceState.PENDING,
                                              "a": InstanceState.ACTIVE}
            assert rt.lookup("c@1") is None and rt.lookup("b@1") is None
            return
        result.unwrap()
        assert events == [("LOADING", n) for n in "cba"]
        assert rt.snapshot().unit("a").uses["b@1"].unit == "b"
        before = rt.lookup("c@1")
        assert before is not None
        reload = ReloadPlan(units_to_reload=[provider])
        assert rt.units_touched_by(reload) == {provider.id, user.id, capture.id}
        events.clear()
        report = rt.reload(reload).unwrap()
        assert report.unloaded == list("abc") and report.loaded == list("cba")
        assert events == [("UNLOADING", n) for n in "abc"] + [("LOADING", n) for n in "cba"]
        with pytest.raises(StaleServiceError):
            _ = before.generation
        assert all(u.generation == 2 and u.state == InstanceState.ACTIVE for u in rt.snapshot().units)
    finally:
        rt.unload_all().unwrap()


STAGED = '''
class Unit:
    def __init__(self, ctx, config):
        key = ctx.id
        ctx.provide(key + "@1", self)
        ctx.on_action("work", self)
        ctx.on_config(key, lambda v: None)
        ctx.lease_buffer("temp", bytearray)
        with ctx.plan_scope("shared"):
            self.value = config[key]
        ctx.derived("shared", rebuild="work", config=[key])
'''


@pytest.mark.covers(edges=("decl", "derive"), ladder=(0, 2), kinds=("logic",))
@pytest.mark.parametrize("cut", [0, 1, 2, 3, 4, "fail", "commit"])
def test_every_slice_discards_all_candidate_effects(tmp_path: Path, pkg: str, cut: int | str) -> None:
    rt = UnitRuntime(PROC)
    base = write_tree(tmp_path / "base", {f"{pkg}/base.py": BODY})
    serving = spec("base", f"{pkg}.base:Unit", provides=["base@1"])
    rt.load_process_plan(ProcessPlan(PROC, Identity("base"), [serving], code_root=str(base))).unwrap()
    code = {f"{pkg}/{u}.py": STAGED for u in "abc"}
    if cut == "fail":
        code[f"{pkg}/b.py"] += "        raise ValueError('half staged')\n"
    root = write_tree(tmp_path / "new", code)
    units = [spec(u, f"{pkg}.{u}:Unit", provides=[f"{u}@1"], config={u: {"type": "int", "default": 3}},
                  capabilities="captures_graph = true\naccept_config = true") for u in "abc"]
    rt.resources.begin(1)
    it = rt.stage_in_slices(units, code_root=str(root))
    original = rt.instance("base")
    try:
        if cut == "fail":
            with pytest.raises(StagingFailed):
                list(it)
        elif cut == "commit":
            assert [v["op"] for v in trace("Slices", "witness-NeverAll")].count("Build") == len(units)
            list(it)
            rt.reload(ReloadPlan(new_code_root=str(root))).unwrap()
            assert all(u.state == InstanceState.ACTIVE and not u.staged for u in rt.snapshot().units)
            assert len(rt.derived()) == 3
        else:
            assert isinstance(cut, int)
            for step in range(cut):
                next(it)
                assert not rt._busy and rt.instance("base") is original
                assert len([u for u in rt.snapshot().units if u.staged and u.state == InstanceState.ACTIVE]) == step
            it.close()
            rt.discard_staged().unwrap()
        rt.resources.finish(1)
        assert rt.instance("base") is original
        if cut != "commit":
            assert rt.snapshot().states() == {"base": InstanceState.ACTIVE}
            assert rt.config.entries() == {} and not rt.derived() and str(root) not in sys.path
            for unit in units:
                inst = InstanceId(PROC, unit.id, 1)
                assert not rt.config.hooks_of(inst) and not rt.resources.held_by(inst)
                assert rt.action_handler(unit.id, "work") is None
                assert rt.lookup(f"{unit.id}@1") is None and unit.manifest.unit.entry_module not in sys.modules
                assert not rt.config.readers_of(unit.id), "a re-added unit reuses generation 1"
    finally:
        it.close()
        rt.unload_all().unwrap()
