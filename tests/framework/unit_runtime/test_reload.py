"""unit-runtime.md §8 tests 6–8: code reload, rollback, native extensions, staging."""

from __future__ import annotations

import importlib.machinery
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

from core.common.framework import FrameworkModules
from core.common.ids import Identity
from core.common.result import Failed, Ok
from tests.framework.support import PROC, events, spec, write_tree
from unit.runtime.errors import StagingFailed
from unit.runtime import (
    ESCALATE_ENGINE,
    ESCALATE_PROCESS,
    InstanceState,
    ProcessPlan,
    ReloadPlan,
    UnitRuntime,
    UnitSpec,
)

Snapshot = Callable[[str, dict[str, str]], Path]

CATALOG = '''
from unit.runtime import Registry

class Catalog:
    def __init__(self, ctx, config):
        self.reg = Registry("catalog")
        ctx.provide("cat@1", self.reg)
'''

POLICY = '''
from {pkg} import helper
from tests.framework.support import events

class Policy:
    def __init__(self, ctx, config):
        ctx.provide("pol@1", self)
        ctx.register("cat@1", ("policy", helper.VALUE))
        events.append(("load", ctx.id))

    def value(self):
        return helper.VALUE
'''

USER = '''
class User:
    def __init__(self, ctx, config):
        self.pol = ctx.use("pol@1")

    def ask(self):
        return self.pol.value()
'''

OTHER = '''
class Other:
    def __init__(self, ctx, config):
        ctx.provide("other@1", self)


class Native:
    def __init__(self, ctx, config):
        pass
'''


@dataclass
class World:
    pkg: str
    v1: Path
    v2: Path
    catalog: UnitSpec
    policy: UnitSpec
    user: UnitSpec
    other: UnitSpec


@pytest.fixture
def world(pkg: str, snapshot: Snapshot) -> World:
    files = {
        f"{pkg}/catalog.py": CATALOG,
        f"{pkg}/helper.py": "VALUE = 1\n",
        f"{pkg}/policy.py": POLICY.format(pkg=pkg),
        f"{pkg}/user.py": USER,
        f"{pkg}/other.py": OTHER,
    }
    v1 = snapshot("v1", files)
    v2 = snapshot("v2", {**files, f"{pkg}/helper.py": "VALUE = 2\n"})
    return World(
        pkg, v1, v2,
        catalog=spec(f"{pkg}.catalog", f"{pkg}.catalog:Catalog", provides=["cat@1"]),
        policy=spec(f"{pkg}.policy", f"{pkg}.policy:Policy", provides=["pol@1"], requires=["cat@1"]),
        user=spec(f"{pkg}.user", f"{pkg}.user:User", requires=["pol@1"]),
        other=spec(f"{pkg}.other", f"{pkg}.other:Other", provides=["other@1"]),
    )


def start(w: World, **kw: object) -> UnitRuntime:
    rt = UnitRuntime(PROC, **kw)  # type: ignore[arg-type]
    units = [w.catalog, w.policy, w.user, w.other]
    rt.load_process_plan(ProcessPlan(PROC, Identity("v1"), units, code_root=str(w.v1))).unwrap()
    return rt


def ask(rt: UnitRuntime, w: World) -> int:
    return rt.instance(w.user.id).ask()  # type: ignore[union-attr]


def catalog(rt: UnitRuntime, w: World) -> list[object]:
    return rt.instance(w.catalog.id).reg.items()  # type: ignore[union-attr]


def helper_change(w: World, **kw: object) -> ReloadPlan:
    return ReloadPlan(changed_modules=[f"{w.pkg}.helper"], new_code_root=str(w.v2), **kw)  # type: ignore[arg-type]


@dataclass(frozen=True)
class ImportState:
    modules: dict[str, int]
    sys_path: list[str]
    package_paths: dict[str, list[str]]


def import_state(pkg: str) -> ImportState:
    mods: dict[str, ModuleType] = {n: m for n, m in sys.modules.items() if n == pkg or n.startswith(pkg + ".")}
    return ImportState(
        {n: id(m) for n, m in mods.items()},
        list(sys.path),
        {n: list(m.__path__) for n, m in mods.items() if hasattr(m, "__path__")},
    )


def unit_state(rt: UnitRuntime) -> tuple[dict[str, InstanceState], list[str]]:
    snap = rt.snapshot()
    return snap.states(), sorted(snap.services)


def test_changed_module_reloads_its_importers_from_the_new_snapshot(world: World) -> None:
    rt = start(world)
    assert ask(rt, world) == 1
    other_gen = rt.snapshot().unit(world.other.id).generation

    report = rt.reload(helper_change(world, units_to_reload=[world.policy])).unwrap()

    assert ask(rt, world) == 2
    assert set(report.reimported) == {f"{world.pkg}.helper", f"{world.pkg}.policy"}
    assert report.unloaded == [world.user.id, world.policy.id]
    assert report.unplanned == []
    assert sys.modules[f"{world.pkg}.helper"].__file__.startswith(str(world.v2))  # type: ignore[union-attr]
    assert sys.modules[world.pkg].__path__ == [str(world.v2 / world.pkg)]
    assert str(world.v1) not in sys.path and str(world.v2) in sys.path
    assert rt.snapshot().unit(world.other.id).generation == other_gen
    assert catalog(rt, world) == [("policy", 2)]


def test_units_missing_from_the_plan_are_reloaded_and_reported(world: World) -> None:
    rt = start(world)
    report = rt.reload(helper_change(world)).unwrap()
    assert report.unplanned == [world.policy.id]
    assert [d.code for d in report.diagnostics] == ["unit.unplanned_reload"]
    assert ask(rt, world) == 2


FAULT_POINTS = [
    "before_unload", "unload:{user}", "unload:{policy}", "after_unload",
    "after_purge", "after_switch", "load:{policy}", "load:{user}", "after_load",
]


@pytest.mark.parametrize("point", FAULT_POINTS)
def test_rollback_from_any_point_restores_everything(world: World, point: str) -> None:
    rt = start(world)
    imports_before = import_state(world.pkg)
    units_before = unit_state(rt)
    catalog_before = catalog(rt, world)

    rt.faults.add(point.format(user=world.user.id, policy=world.policy.id))
    r = rt.reload(helper_change(world, units_to_reload=[world.policy]))

    assert isinstance(r, Failed) and r.has_code("unit.rolled_back")
    assert not r.has_code(ESCALATE_PROCESS)
    assert import_state(world.pkg) == imports_before
    assert unit_state(rt) == units_before
    assert catalog(rt, world) == catalog_before
    assert ask(rt, world) == 1
    rt.faults.clear()
    rt.reload(helper_change(world, units_to_reload=[world.policy])).unwrap()
    assert ask(rt, world) == 2


def test_broken_new_code_rolls_back(world: World, snapshot: Snapshot) -> None:
    broken = snapshot("broken", {
        f"{world.pkg}/catalog.py": CATALOG,
        f"{world.pkg}/helper.py": "VALUE = (\n",
        f"{world.pkg}/policy.py": POLICY.format(pkg=world.pkg),
        f"{world.pkg}/user.py": USER,
        f"{world.pkg}/other.py": OTHER,
    })
    rt = start(world)
    before = import_state(world.pkg)
    r = rt.reload(ReloadPlan(changed_modules=[f"{world.pkg}.helper"], units_to_reload=[world.policy],
                             new_code_root=str(broken)))
    assert isinstance(r, Failed) and r.has_code("unit.not_active")
    assert any("SyntaxError" in d.reason for d in r.diagnostics)
    assert import_state(world.pkg) == before
    assert ask(rt, world) == 1


FULL_AFTER_ONE = '''
from tests.framework.support import events

class Store:
    """Loads once; after that its device has no room for it, as for the old weights in the cache
    a failed reload left (doc/framework-bugs/2026-11-13-a-weight-dtype-change-runs-out-of-memory-and-its-rollback-is-unconfirmed.md)."""

    def __init__(self, ctx, config):
        events.append(("store", str(ctx.id)))
        if len(events) > 1:
            raise MemoryError("no room on the device")
        ctx.provide("store@1", self)
'''


def test_a_rollback_that_cannot_bring_a_unit_back_says_which_and_why_and_not_that_the_old_units_serve(
        pkg: str, snapshot: Snapshot) -> None:
    files = {f"{pkg}/store.py": FULL_AFTER_ONE, f"{pkg}/user.py": USER.replace("pol@1", "store@1")}
    v1 = snapshot("v1", files)
    v2 = snapshot("v2", {**files, f"{pkg}/store.py": FULL_AFTER_ONE + "# v2\n"})
    store = spec(f"{pkg}.store", f"{pkg}.store:Store", provides=["store@1"])
    user = spec(f"{pkg}.user", f"{pkg}.user:User", requires=["store@1"])
    events.clear()
    rt = UnitRuntime(PROC)
    rt.load_process_plan(ProcessPlan(PROC, Identity("v1"), [store, user], code_root=str(v1))).unwrap()

    r = rt.reload(ReloadPlan(changed_modules=[f"{pkg}.store"], units_to_reload=[store], new_code_root=str(v2)))

    assert len(events) == 3  # the first load, the new version's, and the old one's in the rollback
    assert isinstance(r, Failed) and r.has_code(ESCALATE_PROCESS) and not r.has_code("unit.rolled_back")
    [lost] = [d for d in r.diagnostics if d.phase == "rollback"]
    assert lost.severity == "error" and lost.code == ESCALATE_PROCESS
    assert f"{pkg}.store is FAILED: MemoryError: no room on the device" in lost.reason
    assert f"{pkg}.user is PENDING, waiting for ['store@1']" in lost.reason
    assert rt.snapshot().states() == {store.id: InstanceState.FAILED, user.id: InstanceState.PENDING}


def test_declared_native_extension_change_restarts_process_without_unloading(world: World) -> None:
    native = spec(f"{world.pkg}.native", f"{world.pkg}.other:Native",
                  capabilities=f'native_extensions = ["{world.pkg}._fast"]')
    rt = start(world)
    rt.reload(ReloadPlan(units_to_add=[native])).unwrap()
    gens = {u.unit: u.generation for u in rt.snapshot().units}
    events.clear()

    r = rt.reload(ReloadPlan(changed_modules=[f"{world.pkg}._fast"], units_to_reload=[native]))

    assert isinstance(r, Failed) and r.has_code(ESCALATE_PROCESS)
    assert {u.unit: u.generation for u in rt.snapshot().units} == gens
    assert events == []


def test_undeclared_native_module_restarts_process_and_reports_manifest(world: World) -> None:
    ext = next((n for n, m in sys.modules.items()
                if isinstance(getattr(getattr(m, "__spec__", None), "loader", None),
                              importlib.machinery.ExtensionFileLoader)),
               None)
    if ext is None:
        pytest.skip("no extension module loaded")
    rt = start(world)
    r = rt.reload(ReloadPlan(changed_modules=[ext]))
    assert isinstance(r, Failed)
    assert r.has_code(ESCALATE_PROCESS) and r.has_code("manifest.undeclared_native")


def test_framework_change_restarts_engine(world: World) -> None:
    rt = start(world)
    r = rt.reload(ReloadPlan(changed_modules=["unit.runtime.runtime"]))
    assert isinstance(r, Failed) and r.has_code(ESCALATE_ENGINE)


# -- staging (§6.3) ----------------------------------------------------------

KERNEL = '''
class Kernel:
    def __init__(self, ctx, config):
        ctx.register("cat@1", ("kernel", "triton"))
'''


def with_kernel(w: World, snapshot: Snapshot, name: str, kernel: str, helper: str = "VALUE = 1\n") -> Path:
    return snapshot(name, {
        f"{w.pkg}/catalog.py": CATALOG,
        f"{w.pkg}/helper.py": helper,
        f"{w.pkg}/policy.py": POLICY.format(pkg=w.pkg),
        f"{w.pkg}/user.py": USER,
        f"{w.pkg}/other.py": OTHER,
        f"{w.pkg}/kernels/triton_attn.py": kernel,
    })


def kernel_spec(w: World) -> UnitSpec:
    return spec(f"{w.pkg}.kernels.triton_attn", f"{w.pkg}.kernels.triton_attn:Kernel", requires=["cat@1"])


def test_new_unit_is_staged_next_to_old_ones_then_committed(world: World, snapshot: Snapshot) -> None:
    v3 = with_kernel(world, snapshot, "v3", KERNEL)
    rt = start(world)
    gens = {u.unit: u.generation for u in rt.snapshot().units}
    k = kernel_spec(world)

    assert isinstance(rt.stage_new_units([k], code_root=str(v3)), Ok)
    assert rt.snapshot().unit(k.id).staged
    assert ("kernel", "triton") in catalog(rt, world)
    assert {u.unit: u.generation for u in rt.snapshot().units if u.unit != k.id} == gens
    assert sys.path.index(str(world.v1)) < sys.path.index(str(v3))

    report = rt.reload(ReloadPlan(units_to_add=[k], new_code_root=str(v3))).unwrap()
    assert report.unloaded == [] and report.loaded == []
    snap = rt.snapshot()
    assert not snap.unit(k.id).staged and snap.unit(k.id).state is InstanceState.ACTIVE
    assert str(world.v1) not in sys.path and str(v3) in sys.path
    assert sys.modules[world.pkg].__path__ == [str(v3 / world.pkg)]


def test_discarding_staged_units_leaves_no_trace(world: World, snapshot: Snapshot) -> None:
    v3 = with_kernel(world, snapshot, "v3", KERNEL)
    rt = start(world)
    imports_before = import_state(world.pkg)
    units_before = unit_state(rt)
    catalog_before = catalog(rt, world)

    rt.stage_new_units([kernel_spec(world)], code_root=str(v3)).unwrap()
    rt.discard_staged().unwrap()

    assert import_state(world.pkg) == imports_before
    assert unit_state(rt) == units_before
    assert catalog(rt, world) == catalog_before


def test_staging_refuses_units_that_import_changed_modules(world: World, snapshot: Snapshot) -> None:
    kernel = f"from {world.pkg} import helper\n" + KERNEL
    v3 = with_kernel(world, snapshot, "v3", kernel, helper="VALUE = 3\n")
    rt = start(world)
    r = rt.stage_new_units([kernel_spec(world)], code_root=str(v3), changed_modules=[f"{world.pkg}.helper"])
    assert isinstance(r, Failed) and r.has_code("unit.stage_needs_safe_point")
    assert str(v3) not in sys.path


HELPER_KERNEL = '''
from {pkg} import helper

class Kernel:
    def __init__(self, ctx, config):
        self.value = helper.VALUE
        ctx.register("cat@1", ("kernel", "triton"))
'''


def test_staging_refuses_units_that_import_changed_modules_not_loaded_here(world: World, snapshot: Snapshot) -> None:
    """unit-runtime.md §8 test 9: the changed module would be found in the old snapshot first."""
    v3 = with_kernel(world, snapshot, "v3", HELPER_KERNEL.format(pkg=world.pkg), helper="VALUE = 3\n")
    rt = UnitRuntime(PROC)
    rt.load_process_plan(ProcessPlan(PROC, Identity("v1"), [world.catalog, world.other],
                                     code_root=str(world.v1))).unwrap()
    assert f"{world.pkg}.helper" not in sys.modules
    k = kernel_spec(world)
    r = rt.stage_new_units([k], code_root=str(v3), changed_modules=[f"{world.pkg}.helper"])
    assert isinstance(r, Failed) and r.has_code("unit.stage_needs_safe_point")
    assert f"{world.pkg}.helper" not in sys.modules and str(v3) not in sys.path

    rt.reload(ReloadPlan(changed_modules=[f"{world.pkg}.helper"], units_to_add=[k], new_code_root=str(v3))).unwrap()
    assert rt.instance(k.id).value == 3  # type: ignore[union-attr]


def test_a_staged_unit_that_imports_a_changed_module_fails_the_reload(world: World, snapshot: Snapshot) -> None:
    v3 = with_kernel(world, snapshot, "v3", HELPER_KERNEL.format(pkg=world.pkg), helper="VALUE = 3\n")
    rt = start(world)
    k = kernel_spec(world)
    rt.stage_new_units([k], code_root=str(v3)).unwrap()  # the plan forgot that helper changed
    before = unit_state(rt)
    r = rt.reload(ReloadPlan(changed_modules=[f"{world.pkg}.helper"], units_to_add=[k], new_code_root=str(v3)))
    assert isinstance(r, Failed) and r.has_code("unit.staged_imports_changed")
    assert unit_state(rt) == before and ask(rt, world) == 1


def test_modified_modules_cannot_be_staged(world: World) -> None:
    rt = start(world)
    again = spec(f"{world.pkg}.policy2", f"{world.pkg}.policy:Policy", provides=["pol2@1"], requires=["cat@1"])
    r = rt.stage_new_units([again], code_root=str(world.v2))
    assert isinstance(r, Failed) and r.has_code("unit.stage_existing_module")


def test_a_package_imported_from_elsewhere_follows_the_code_root(world: World, tmp_path: Path) -> None:
    """In the control plane, ``core`` (framework code: the package itself) was imported from where the process started, before any
    snapshot existed; its ``__path__`` points into the snapshot (``_prefer_root``), not its
    ``__file__``. Reload must still switch, back up and restore that ``__path__``: a changed
    module, a new module and a changed sub-package ``__init__`` all come from the new snapshot,
    and a rollback puts the old search path back."""
    start_dir = write_tree(tmp_path / "start", {f"{world.pkg}/__init__.py": ""})
    sys.path.insert(0, str(start_dir))
    __import__(world.pkg)
    default = FrameworkModules.default()
    rt = start(world, framework=FrameworkModules(default.prefixes | {world.pkg}, default.exact | {world.pkg}))
    package = sys.modules[world.pkg]
    assert package.__file__ is not None and package.__file__.startswith(str(start_dir))
    assert ask(rt, world) == 1

    files = {f"{world.pkg}/{n}.py": src for n, src in {
        "catalog": CATALOG, "policy": POLICY.format(pkg=world.pkg), "user": USER, "other": OTHER}.items()}
    v3 = write_tree(tmp_path / "v3" / "engine", {
        **files, f"{world.pkg}/helper.py": "VALUE = 3\n", f"{world.pkg}/fresh.py": "FRESH = True\n",
        f"{world.pkg}/sub/__init__.py": "MARK = 3\n"})
    v2_with_sub = write_tree(world.v2, {f"{world.pkg}/sub/__init__.py": "MARK = 2\n"})
    rt.reload(ReloadPlan(changed_modules=[f"{world.pkg}.helper"], units_to_reload=[world.policy],
                         new_code_root=str(v2_with_sub))).unwrap()
    assert ask(rt, world) == 2
    assert sys.modules[f"{world.pkg}.helper"].__file__ == str(world.v2 / world.pkg / "helper.py")
    assert __import__(f"{world.pkg}.sub", fromlist=["MARK"]).MARK == 2
    path_before = list(package.__path__)
    assert path_before[0] == str(world.v2 / world.pkg)

    rt.faults.add("after_load")
    r = rt.reload(ReloadPlan(changed_modules=[f"{world.pkg}.helper", f"{world.pkg}.sub"],
                             units_to_reload=[world.policy], new_code_root=str(v3)))
    assert isinstance(r, Failed) and r.has_code("unit.rolled_back") and not r.has_code(ESCALATE_PROCESS)
    assert list(package.__path__) == path_before and ask(rt, world) == 2

    rt.reload(ReloadPlan(changed_modules=[f"{world.pkg}.helper", f"{world.pkg}.sub"],
                         units_to_reload=[world.policy], new_code_root=str(v3))).unwrap()
    assert ask(rt, world) == 3
    assert sys.modules[f"{world.pkg}.helper"].__file__ == str(v3 / world.pkg / "helper.py")
    assert __import__(f"{world.pkg}.fresh", fromlist=["FRESH"]).__file__ == str(v3 / world.pkg / "fresh.py")
    assert __import__(f"{world.pkg}.sub", fromlist=["MARK"]).MARK == 3
    assert package.__path__[0] == str(v3 / world.pkg) and str(world.v2 / world.pkg) not in package.__path__


def test_unit_code_imported_from_elsewhere_is_loaded_again_from_the_snapshot(world: World, tmp_path: Path) -> None:
    """A control plane inside another process (a test) may find a unit's library already imported
    from outside any snapshot. The first load drops it, so units run the snapshot's version; framework
    code stays as it was loaded."""
    start_dir = write_tree(tmp_path / "start", {f"{world.pkg}/helper.py": "VALUE = 0\n"})
    sys.path.insert(0, str(start_dir))
    stale = __import__(f"{world.pkg}.helper", fromlist=["VALUE"])
    framework_before = {n: m for n, m in sys.modules.items() if n.startswith(("core.common", "unit.runtime"))}
    rt = start(world)
    assert ask(rt, world) == 1
    assert sys.modules[f"{world.pkg}.helper"] is not stale
    assert sys.modules[f"{world.pkg}.helper"].__file__ == str(world.v1 / world.pkg / "helper.py")
    assert all(sys.modules[n] is m for n, m in framework_before.items())


STAGED = '''
from tests.framework.support import events


class Bad:
    def __init__(self, ctx, config):
        raise RuntimeError("cannot build")


class Good:
    def __init__(self, ctx, config):
        events.append(("built", ctx.id))
        ctx.provide("good@1", self)


class Waiting:
    """Already in the process, waiting for a service a staged unit brings; it fails once built."""
    def __init__(self, ctx, config):
        ctx.use("good@1")
        raise RuntimeError("the waiting unit fails")
'''


def staged_world(w: World, snapshot: Snapshot) -> Path:
    files = {f"{w.pkg}/{n}.py": src for n, src in {
        "catalog": CATALOG, "helper": "VALUE = 1\n", "policy": POLICY.format(pkg=w.pkg), "user": USER,
        "other": OTHER}.items()}
    return snapshot("v3", {**files, f"{w.pkg}/staged.py": STAGED})


def test_sliced_staging_stops_at_the_first_staged_unit_that_fails(world: World, snapshot: Snapshot) -> None:
    """Review of #15: once a new unit failed the staging fails, so no further one is built."""
    v3 = staged_world(world, snapshot)
    rt = start(world)
    before = unit_state(rt)
    bad = spec(f"{world.pkg}.a_bad", f"{world.pkg}.staged:Bad")  # built first: slots go in id order
    good = spec(f"{world.pkg}.b_good", f"{world.pkg}.staged:Good", provides=["good@1"])
    slices = rt.stage_in_slices([bad, good], code_root=str(v3))
    next(slices)  # checks and declarations
    with pytest.raises(StagingFailed) as e:
        next(slices)  # builds a_bad, which fails: the staging fails in the same slice
    assert any(d.subject == bad.id for d in e.value.failed.diagnostics)
    assert ("built", good.id) not in events
    assert unit_state(rt) == before


def test_a_waiting_unit_that_fails_does_not_fail_the_staging(world: World, snapshot: Snapshot) -> None:
    """A unit already in the process may wait for a service a staged unit brings. If it fails once
    built, that is its failure, not the staging's: the same as when staging builds all at once."""
    v3 = staged_world(world, snapshot)
    rt = UnitRuntime(PROC)
    waiting = spec(f"{world.pkg}.waiting", f"{world.pkg}.staged:Waiting", requires=["good@1"])
    rt.load_process_plan(ProcessPlan(PROC, Identity("v3"), [world.catalog, waiting], code_root=str(v3))).unwrap()
    good = spec(f"{world.pkg}.b_good", f"{world.pkg}.staged:Good", provides=["good@1"])
    for _ in rt.stage_in_slices([good], code_root=str(v3)):
        pass
    snap = rt.snapshot()
    assert snap.unit(good.id).staged and snap.unit(good.id).state is InstanceState.ACTIVE
    assert snap.unit(waiting.id).state is InstanceState.FAILED


def test_reload_and_rollback_reclaim_platform_memory(world: World, snapshot: Snapshot) -> None:
    """Unloading units during reload, rollback, discard_staged, and shutdown reclaims cached platform memory."""
    from platforms.fake import FakePlatform

    platform = FakePlatform()
    rt = UnitRuntime(PROC, platform=platform)
    rt.load_process_plan(
        ProcessPlan(PROC, Identity("v1"), [world.catalog, world.policy, world.user, world.other], code_root=str(world.v1))
    ).unwrap()
    assert platform.reclaim_calls == 0

    # Successful reload: once after purging old modules + once after resources.finish()
    rt.reload(ReloadPlan(changed_modules=[f"{world.pkg}.helper"], new_code_root=str(world.v2))).unwrap()
    assert platform.reclaim_calls == 2

    # Failing reload where no new unit activates (fresh == []): forward unload + rollback + resources.finish()
    before_fail = platform.reclaim_calls
    broken = snapshot("v_bad", {f"{world.pkg}/helper.py": "VALUE = 1\n", f"{world.pkg}/policy.py": "raise RuntimeError('boom')\n"})
    r = rt.reload(ReloadPlan(changed_modules=[f"{world.pkg}.policy"], new_code_root=str(broken)))
    assert isinstance(r, Failed)
    assert platform.reclaim_calls == before_fail + 3

    # Partial-load rollback: policy activates (ACTIVE), then user fails -> rollback unloads policy and reclaims
    before_partial = platform.reclaim_calls
    partial = snapshot("v_partial", {
        f"{world.pkg}/helper.py": "VALUE = 9\n",
        f"{world.pkg}/policy.py": POLICY.format(pkg=world.pkg),
        f"{world.pkg}/user.py": "class User:\n    def __init__(self, ctx, config):\n        ctx.use('pol@1')\n        raise RuntimeError('user boom')\n",
    })
    r2 = rt.reload(ReloadPlan(changed_modules=[f"{world.pkg}.helper", f"{world.pkg}.user"], new_code_root=str(partial)))
    assert isinstance(r2, Failed)
    assert platform.reclaim_calls == before_partial + 3

    # Discarding a staged unit also reclaims memory
    v3 = staged_world(world, snapshot)
    good = spec(f"{world.pkg}.b_good", f"{world.pkg}.staged:Good", provides=["good@1"])
    rt.stage_new_units([good], code_root=str(v3)).unwrap()
    before_discard = platform.reclaim_calls
    rt.discard_staged().unwrap()
    assert platform.reclaim_calls == before_discard + 1

    before_unload = platform.reclaim_calls
    rt.unload_all().unwrap()
    assert platform.reclaim_calls == before_unload + 1
