"""Declarative (all subsets / all orders) oracles for Impact, Manifest and Staging."""
from __future__ import annotations

from itertools import combinations, permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings, strategies as st

from core.change.state import IdentityManifest
from core.change.types import ChangeSet
from core.common.framework import FrameworkModules
from core.common.ids import Identity, UnitId
from core.common.result import Failed
from core.deps.planner import World, plan
from core.manifest.checks import _roles, check_tree
from core.sourcetree import Tree, UnitSource, read_tree
from core.supervisor.protocol import ProcIntrospection, ReadRecord, UnitBrief
from deploy.pkg.verify import _gate1_check_tree
from tests.framework.support import GENERIC_UNIT, manifest_toml, spec, write_tree
from tests.units.core.test_deps import W0, _hashes, only, reloaded, topology
from unit.runtime import DerivedArtifact, InstanceState, ProcessPlan, ReloadPlan, UnitRuntime

U = tuple(map(UnitId, ("a", "b", "c")))
SETS = [set(c) for n in range(4) for c in combinations(U, n)]
EDGES = list(permutations(U, 2))


@pytest.mark.covers(edges=("decl",), kinds=("logic",))
def test_manifest_accepts_exactly_loadable_roles() -> None:
    """Every edge absent, mandatory or optional. A permutation is an independent load certificate."""
    for labels in product(range(3), repeat=len(EDGES)):
        edges = dict(zip(EDGES, labels, strict=True))
        tree = Tree(Path("."), {}, {}, {}, [])
        for u in U:
            def services(label: int) -> list[str]:
                return [f"{v}@1" for v in U if edges.get((u, v)) == label]

            m = spec(u, f"{u}:Unit", provides=[f"{u}@1"], requires=services(1), optional=services(2)).manifest
            tree.units[u] = UnitSource(m, tree.root)
        valid = any(all(p.index(v) < p.index(u) for (u, v), l in edges.items() if l == 1)
                    for p in permutations(U))
        errors = []
        _roles(tree, topology(), errors)
        assert (not errors) == valid, edges


@pytest.mark.parametrize("service", ["a@1", "proc.control@1", "proc.streams@1"])
def test_service_exclusivity_includes_the_host(tmp_path: Path, service: str) -> None:
    files = {"a/unit.toml": manifest_toml("a", "a.unit:Unit", provides=["a@1"]), "a/unit.py": GENERIC_UNIT,
             "b/unit.toml": manifest_toml("b", "b.unit:Unit", provides=[service]), "b/unit.py": GENERIC_UNIT}
    errors, _ = check_tree(write_tree(tmp_path, files), topology(), FrameworkModules.default())
    assert "manifest.service_conflict" in {e.code for e in errors}


def test_installed_models_are_alternatives_only_during_package_verification(tmp_path: Path) -> None:
    files = {"framework.toml": "[framework]\nmodules = []\n"}
    for name in ("a", "b", "consumer"):
        services = ["consumer@1"] if name == "consumer" else ["model@1"]
        files[f"{name}/unit.toml"] = manifest_toml(name, f"{name}.unit:Unit", provides=services,
                                                   requires=["model@1"] if name == "consumer" else [])
        files[f"{name}/unit.py"] = GENERIC_UNIT
    root = write_tree(tmp_path, files)
    errors, _ = check_tree(root, topology(), FrameworkModules.default())
    assert {e.code for e in errors} == {"manifest.service_conflict"}
    assert any("pkg.service_conflict" in e for e in _gate1_check_tree(root)[0])
    assert not _gate1_check_tree(root, allow_multiple_models=True)[0]
    # A cycle in the first alternative must not be hidden by the second provider.
    write_tree(root, {"a/unit.toml": manifest_toml("a", "a.unit:Unit", provides=["model@1"],
                                                  requires=["consumer@1"])})
    assert any("manifest.service_cycle" in e for e in _gate1_check_tree(root, allow_multiple_models=True)[0])


@pytest.mark.parametrize("native", ["pkg/a/fast.so", "pkg/a/fast.abi3.so", "pkg/a/fast.pyd"])
def test_native_alias_is_the_same_binary_at_check_and_reload(tmp_path: Path, pkg: str, native: str) -> None:
    name = native.replace("pkg/", pkg + "/")
    module = f"{pkg}.a.fast"
    uid = f"{pkg}.a"
    code = {f"{pkg}/a/unit.py": GENERIC_UNIT, name: "stub"}
    for declared in (name, module):
        unit = spec(uid, uid + ".unit:Unit", capabilities=f'native_extensions = ["{declared}"]')
        tree = write_tree(tmp_path, {**code, f"{pkg}/a/unit.toml": manifest_toml(
            uid, uid + ".unit:Unit", capabilities=f'native_extensions = ["{declared}"]')})
        assert check_tree(tree, topology(), FrameworkModules.default()) == ([], [])
        runtime = UnitRuntime(W0)
        try:
            runtime.load_process_plan(ProcessPlan(W0, Identity("base"), [unit], code_root=str(tree))).unwrap()
            result = runtime.reload(ReloadPlan(changed_modules=[module]))
            assert isinstance(result, Failed) and result.has_code("escalate.restart_process")
        finally:
            runtime.unload_all()


@pytest.mark.parametrize("control", [False, True])
def test_shared_native_declared_by_module_restarts_its_consumer(tmp_path: Path, control: bool) -> None:
    role = "control" if control else "worker"
    files = {"a/unit.py": GENERIC_UNIT, "a/unit.toml": manifest_toml(
        "a", "a.unit:Unit", process=[role], capabilities='native_extensions = ["shared.fast"]')}
    old = read_tree(write_tree(tmp_path / "old", {**files, "shared/fast.abi3.so": "1"}))
    new = read_tree(write_tree(tmp_path / "new", {**files, "shared/fast.abi3.so": "2"}))
    proc = type(W0)(W0.host, role, 0)
    intro = ProcIntrospection(proc, Identity("b"), [UnitBrief("a", InstanceState.ACTIVE)])
    before = IdentityManifest(_hashes(old.root), topology=topology())
    after = IdentityManifest(_hashes(new.root), topology=topology())
    result = plan(World(ChangeSet(Identity("b")), before, after, old, new, {} if control else {proc: intro},
                        intro if control else None, FrameworkModules.default())).unwrap()
    assert result.restart_engine if control else only(result).restart is not None


@pytest.mark.covers(edges=("decl", "derive"), ladder=(1, 2, 3), kinds=("logic",))
@settings(max_examples=90, deadline=None)
@given(st.sets(st.sampled_from(EDGES)), st.sampled_from(SETS),
       st.sampled_from(["input", "build", "entry", "optional", "startup", "unhooked", "live", "plan"]),
       st.permutations(U))
def test_least_reload_and_exact_rebuild(edges, hooks, cause: str, order) -> None:
    base = {"lib/leaf.py": "V = 1", "lib/middle.py": "from .leaf import V", "a/data.cu": "old"}
    for u in U:
        manifest = manifest_toml(u, f"{u}.unit:Unit", build=f"{u}.build:make", optional=["new@1"],
                                 config={u: {"type": "int", "default": 1, "binding":
                                         "startup" if cause == "startup" else "plan" if cause == "plan" else "live"}})
        base[f"{u}/unit.toml"] = manifest.replace("[unit]", '[unit]\nbuild_inputs = ["*.cu"]')
        for root in ("unit", "build"):
            path = "build" if cause == "build" else "unit"
            base[f"{u}/{root}.py"] = "from lib.middle import V" if u == "a" and root == path else ""
    if cause == "optional":
        for u in U[1:]:
            base[f"{u}/unit.toml"] = base[f"{u}/unit.toml"].replace('["new@1"]', "[]")
    new = dict(base)
    if cause == "input":
        new["a/data.cu"] = "changed"
    elif cause in ("build", "entry"):
        new["lib/leaf.py"] = "V = 2"
    elif cause == "optional":
        new.update({"extra/unit.toml": manifest_toml("extra", "extra.unit:Unit", provides=["new@1"]),
                    "extra/unit.py": GENERIC_UNIT})
    with TemporaryDirectory() as directory:
        old = read_tree(write_tree(Path(directory) / "base", base))
        target = read_tree(write_tree(Path(directory) / "new", new))
        config = {"a": 2} if cause in {"startup", "unhooked", "live", "plan"} else {}
        intro = ProcIntrospection(W0, Identity("b"), [UnitBrief(u, InstanceState.ACTIVE) for u in U],
            reads=[ReadRecord("a", U[0], "plan_build" if cause == "plan" else "runtime",
                              hooked=cause != "unhooked", artifact="g")],
            artifacts=[DerivedArtifact(u, "g", "build" if u in hooks else "",
                                       ["a"] if cause == "plan" and u == "a" else [],
                                       [v for v in U if (u, v) in edges]) for u in order],
            config={u: 1 for u in U})
        before = IdentityManifest(_hashes(old.root), topology=topology())
        after = IdentityManifest(_hashes(target.root), config=config, topology=topology())
        pa = only(plan(World(ChangeSet(Identity("b"), config=config), before, after, old, target,
                             {W0: intro}, None, FrameworkModules.default())).unwrap())
    seed = set() if cause == "live" or (cause == "plan" and "a" in hooks) else {"a"}

    def affected(d: set[UnitId]) -> set[UnitId]:
        return {u for u, v in edges if v in d} | ({U[0]} if cause == "plan" else set())

    closed = [d for d in SETS if seed <= d and affected(d) - hooks <= d]
    least = set.intersection(*closed)
    assert set(reloaded(pa)) == least
    assert [a.unit for a in pa.actions] == sorted((affected(least) & hooks) - least)
    assert pa.config == config


@pytest.mark.covers(edges=("decl",), ladder=(0, 2), kinds=("logic",))
@settings(max_examples=70, deadline=None)
@given(st.sets(st.sampled_from(EDGES)), st.sampled_from(SETS), st.booleans(), st.booleans())
def test_greatest_safe_stage(edges, blocked, collective: bool, config_edge: bool) -> None:
    files = {"lib.py": "x = 2"}
    for u in U:
        deps = [v for v in U if (u, v) in edges]
        files[f"{u}/unit.toml"] = manifest_toml(
            u, f"{u}.unit:Unit", provides=[f"{u}@1"], optional=[] if config_edge else [f"{v}@1" for v in deps],
            config={u: {"type": "int", "default": 1}}, reads=deps if config_edge else [],
            capabilities=f"collective = {str(collective).lower()}")
        files[f"{u}/unit.py"] = "import lib" if u in blocked else ""
    with TemporaryDirectory() as directory:
        old = read_tree(write_tree(Path(directory) / "old", {"lib.py": "x = 1"}))
        target = read_tree(write_tree(Path(directory) / "new", files))
        topo = topology(2)
        before = IdentityManifest(_hashes(old.root), topology=topo)
        after = IdentityManifest(_hashes(target.root), topology=topo)
        intro = ProcIntrospection(W0, Identity("b"), [])
        pa = only(plan(World(ChangeSet(Identity("b")), before, after, old, target, {W0: intro}, None,
                             FrameworkModules.default())).unwrap())
    safe = [s for s in SETS if not s & blocked and all(u not in s or v in s for u, v in edges)]
    largest = set() if collective else set.union(*safe)
    assert {s.id for s in pa.stage} == largest
    assert pa.reload is not None and {s.id for s in pa.reload.units_to_add} == set(U) - largest
