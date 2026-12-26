"""Shape order, dispatch partition and capture reverse-edge checks."""
from __future__ import annotations

from itertools import permutations, product

from hypothesis import given, settings, strategies as st
import pytest

from core.contracts.kernels import Definition, Implementation, Solution
from core.kernels.dispatch import Binding, Dispatch
from core.kernels.unit import KernelCatalog
from core.plan.graph import Dependencies
from tests.framework.formal.replay import controls, trace


@settings(max_examples=110, deadline=None)
@given(st.lists(st.integers(1, 7), min_size=1, max_size=8), st.integers(0, 7))
def test_partition_replace_is_atomic(lengths: list[int], offset: int) -> None:
    limit = sum(lengths)
    table = Dispatch({"limits": {"graph": limit}, "entries": {"graph": {"f": "old"}}})
    plans = [Binding() for _ in range(limit)]
    for i, plan in enumerate(plans, 1):
        table.bind(plan, "graph", "f", i, "old")
    rows: list[tuple[int, int, str]] = []
    labels: list[str] = []
    for j, length in enumerate(lengths):
        label = f"impl{j}" if j % 2 == 0 else "old"
        rows.append((len(labels)+1, len(labels)+length, label))
        labels.extend([label]*length)
    for delta in (-1, 1):
        bad = rows.copy()
        i = offset % len(rows)
        lo, hi, impl = bad[i]
        bad[i] = lo+delta, hi, impl
        with pytest.raises(ValueError):
            table.replace("graph", "f", bad)
        assert all(table.match("graph", "f", n) == "old" for n in range(1, limit+1))
        assert all(p.version == 0 for p in plans)
    table.replace("graph", "f", rows)
    assert table.buckets("graph", ["f"]) == tuple(hi for _, hi, _ in rows)
    for n, p in enumerate(plans, 1):
        assert table.match("graph", "f", n) == labels[n-1]
        assert p.version == int(labels[n-1] != "old")
    for bad_row in (0, -1, limit+1):
        with pytest.raises(LookupError):
            table.match("graph", "f", bad_row)


def test_specialization_matches_strict_shape_set_inclusion() -> None:
    variants: list[Solution] = []
    denotation: list[set[tuple[int, ...]]] = []
    for backend, a, b in product(["x", "y"], [[], [1], [2], [1, 2]], [[], [1], [2], [2, 1]]):
        shapes = {k: v for k, v in [("a", a), ("b", b)] if v}
        variants.append(Solution(f"{backend}.{len(variants)}", "f", "", shapes=shapes))
        # 0 represents the rest of the domain, including an absent axis.
        denotation.append(set(product(a or [0, 1, 2], b or [0, 1, 2])))
    rel = {(i, j) for i, x in enumerate(variants) for j, y in enumerate(variants)
           if KernelCatalog._specializes(x, y)}
    assert rel == {(i, j) for i, x in enumerate(denotation) for j, y in enumerate(denotation)
                   if x < y and variants[i].id[0] == variants[j].id[0]}
    for i, j in rel:
        assert (j, i) not in rel and (i, i) not in rel
        assert all((i, k) in rel for p, k in rel if p == j)


def impl(i: int) -> Implementation:
    return Implementation(Solution(f"fast.{i}", "f", "k:fn", shapes={"n": [1]} if i == 3 else {},
                                   capturable=True), lambda: i)


@pytest.mark.parametrize("order", list(permutations([1, 2, 3, 4])))
def test_registration_permutations_and_ambiguity(order: tuple[int, ...]) -> None:
    cat = KernelCatalog([])
    cat.register(Definition("f", "", "fast.1"))
    for i in order:
        if i == 4:
            cat.register(Implementation(Solution("alt.4", "f", "", shapes={"n": [2]}), lambda: 4))
        else:
            cat.register(impl(i))
    assert cat.call("f", {"n": 1}) == 3
    assert cat.call("f", {}) == 2
    with pytest.raises(ValueError, match="ambiguous"):
        cat.call("f", {"n": 2})
    assert cat.select("f", {"n": 2}, capture=True).solution == "fast.2"


@pytest.mark.parametrize("case", controls("KernelLinks", witnesses_only=True))
def test_link_trace(case: str) -> None:
    table = Dispatch({"limits": {"graph": 4}, "entries": {"graph": {"f": "fast.1"}}})
    cat = KernelCatalog([], dispatch=table)
    cat.register(Definition("f", "", "fast.1"))
    undo = {1: cat.register(impl(1))}
    fixed, dynamic = Binding(), Binding()
    for s in trace("KernelLinks", case):
        if s["op"] in ("init", "link"):
            fixed = cat.begin()
            selected = cat.select("f", {"n": 1}, capture=True)
            assert selected.solution == f"fast.{s['captured']}"
            dynamic = cat.begin()
            assert cat.call("f", {"n": 1}) == s["choice"]
        elif s["op"] == "insert":
            i, = set(s["impl"]) - set(undo)
            undo[i] = cat.register(impl(i))
        elif s["op"] == "remove":
            i, = set(undo) - set(s["impl"])
            undo.pop(i)()
        elif s["op"] == "replace":
            table.replace("graph", "f", f"fast.{s['pin']}")
        assert bool(dynamic.version) == s["stale"]
        assert bool(fixed.version) == s["pinnedStale"]


def catalog(table: Dispatch | None = None) -> KernelCatalog:
    cat = KernelCatalog([], dispatch=table)
    cat.register(Definition("f", "", "fast.1"))
    cat.register(impl(1))
    return cat


def test_missing_new_solution_edge_across_two_generations() -> None:
    cat = catalog()
    slot = cat.slot("f", n=1)
    deps = Dependencies([], [], cat.begin())
    assert slot.run() == 1 and slot.run is cat.resolve("fast.1")
    cat.register(impl(2))
    assert not deps.valid() and slot.run() == 2
    deps = Dependencies([], [], cat.begin())
    cat.register(impl(3))
    assert not deps.valid() and slot.run() == 3
    deps = Dependencies([], [], cat.begin())
    cat.register(Implementation(Solution("alt.any", "f", ""), lambda: 4))
    assert not deps.valid()
    with pytest.raises(ValueError, match="ambiguous"):
        slot.run()


def test_locked_common_cell_change_rearms_direct_slot() -> None:
    table = Dispatch({"limits": {"common": 4}, "entries": {"common": {"f": "fast.1"}}})
    cat = catalog(table)
    cat.register(impl(2))
    slot = cat.slot("f")
    assert slot.run() == 1 and slot.run is cat.resolve("fast.1")
    table.replace("common", "f", "fast.2")
    assert slot.run() == 2 and slot.run is cat.resolve("fast.2")


def test_nested_recording_relinks_the_call_after_inner_failure() -> None:
    cat = catalog()
    slot = cat.slot("f")
    with cat.recording() as outer:
        inner: set[str] = set()
        with pytest.raises(RuntimeError):
            with cat.recording() as inner:
                assert slot.run() == 1
                raise RuntimeError
        assert inner == {"fast.1"}
        assert not outer
        assert slot.run() == 1
        assert outer == {"fast.1"}
    assert cat._trace is None and slot.run is cat.resolve("fast.1")


def test_definition_removal_revokes_capture() -> None:
    cat = KernelCatalog([])
    remove = cat.register(Definition("f", "", "fast.1"))
    cat.register(impl(1))
    deps = Dependencies([], [], cat.begin())
    cat.select("f", {})
    remove()
    assert not deps.valid()
    with pytest.raises(LookupError):
        cat.select("f", {})


def test_fractional_adjacent_endpoints_cannot_hide_an_uncovered_integer() -> None:
    table = Dispatch({"limits": {"graph": 3}, "entries": {"graph": {"f": "original"}}})
    # 1.5 + 1 equals 2.5 but neither inclusive interval contains row count 2.
    with pytest.raises(ValueError):
        table.replace("graph", "f", [(1, 1.5, "small"), (2.5, 3, "large")])
    assert table.match("graph", "f", 2) == "original"
