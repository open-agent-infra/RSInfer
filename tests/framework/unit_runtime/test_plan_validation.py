"""Plan validation regressions in the unit runtime:

* a failed ``load_process_plan`` rolls back only the units this call created, never a
  unit that was already live (a duplicate listing must not delete its slot);
* a ``ReloadPlan`` listing one unit for both reload and removal is rejected before
  anything is mutated, instead of raising ``KeyError`` mid-reload.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from core.common.ids import Identity
from core.common.result import Failed, Ok
from tests.framework.support import GENERIC_UNIT, PROC, spec
from unit.runtime import (
    InstanceState,
    ProcessPlan,
    ReloadPlan,
    UnitRuntime,
    UnitSpec,
)

Snapshot = Callable[[str, dict[str, str]], Path]


def plan(units: list[UnitSpec], root: Path | None = None) -> ProcessPlan:
    return ProcessPlan(PROC, Identity("id0"), units, code_root=str(root) if root else None)


@pytest.fixture
def generic(pkg: str, snapshot: Snapshot) -> Callable[..., UnitSpec]:
    """Specs for the generic toy unit, all in one snapshot."""
    root = snapshot("v1", {f"{pkg}/generic.py": GENERIC_UNIT})

    def make(uid: str, **kw: object) -> UnitSpec:
        return spec(f"{pkg}.{uid}", f"{pkg}.generic:Unit", **kw)  # type: ignore[arg-type]

    make.root = root  # type: ignore[attr-defined]
    return make


def test_duplicate_load_keeps_the_live_unit(generic: Callable[..., UnitSpec]) -> None:
    rt = UnitRuntime(PROC)
    a = generic("a", provides=["svc.a@1"])
    assert isinstance(rt.load_process_plan(plan([a], generic.root)), Ok)  # type: ignore[attr-defined]
    assert rt.snapshot().unit(a.id).state is InstanceState.ACTIVE

    r = rt.load_process_plan(plan([a], generic.root))  # type: ignore[attr-defined]
    assert isinstance(r, Failed) and r.has_code("unit.duplicate")

    # the already-live unit keeps its slot, its service and its registrations
    assert rt.spec_of(a.id) is not None
    info = rt.snapshot().unit(a.id)
    assert info.state is InstanceState.ACTIVE
    assert info.provides == ["svc.a@1"]
    assert "svc.a@1" in rt.snapshot().services

    # and unload_all can still unload it (it iterates the slots)
    rt.unload_all().unwrap()
    assert "svc.a@1" not in rt.snapshot().services


def test_failed_load_rolls_back_only_the_units_it_created(generic: Callable[..., UnitSpec]) -> None:
    rt = UnitRuntime(PROC)
    a = generic("a", provides=["svc.a@1"], config={"toy.a": {"type": "int", "default": 1}})
    rt.load_process_plan(plan([a], generic.root)).unwrap()  # type: ignore[attr-defined]
    b = generic("b", config={"toy.b": {"type": "int", "default": 2}})

    # a is already live (duplicate), b is new: the plan fails, so b's slot and config
    # declarations are rolled back while a keeps serving.
    r = rt.load_process_plan(plan([a, b], generic.root))  # type: ignore[attr-defined]
    assert isinstance(r, Failed) and r.has_code("unit.duplicate")
    assert rt.spec_of(b.id) is None
    assert rt.config.owner_of("toy.b") is None
    assert rt.config.owner_of("toy.a") == a.id
    assert rt.spec_of(a.id) is not None
    assert rt.snapshot().unit(a.id).state is InstanceState.ACTIVE
    assert "svc.a@1" in rt.snapshot().services


def test_reload_and_remove_conflict_is_rejected(generic: Callable[..., UnitSpec]) -> None:
    rt = UnitRuntime(PROC)
    a = generic("a", provides=["svc.a@1"], config={"toy.k": {"type": "int", "default": 1}})
    rt.load_process_plan(plan([a], generic.root)).unwrap()  # type: ignore[attr-defined]
    states_before = rt.snapshot().states()
    services_before = dict(rt.snapshot().services)
    config_before = rt.config.entries()

    new_a = generic("a", provides=["svc.a@1"])
    r = rt.reload(ReloadPlan(units_to_reload=[new_a], units_to_remove=[a.id]))

    assert isinstance(r, Failed) and r.has_code("unit.reload_remove_conflict")
    # rejected before any mutation: slot, state, services and config are untouched
    assert rt.spec_of(a.id) is not None
    assert rt.snapshot().states() == states_before
    assert dict(rt.snapshot().services) == services_before
    assert rt.config.entries() == config_before
    assert rt.snapshot().unit(a.id).state is InstanceState.ACTIVE

    # the runtime is not left busy or broken: a valid reload still works
    rt.reload(ReloadPlan(units_to_reload=[new_a])).unwrap()
    assert rt.snapshot().unit(a.id).state is InstanceState.ACTIVE
