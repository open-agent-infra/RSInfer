"""core.kernels.dispatch: a re-bind restores the reverse edge, and an empty range fails closed."""

from __future__ import annotations

import pytest

from core.contracts.kernels import Definition, Implementation, Solution
from core.kernels.dispatch import Binding, Dispatch
from core.kernels.unit import KernelCatalog


def table(limit: int, entries: object) -> Dispatch:
    return Dispatch({"limits": {"decode": limit}, "entries": {"decode": {"m": entries}}})


def test_rebinding_the_same_solution_restores_the_reverse_edge() -> None:
    """``invalidate`` drops the reverse edge but leaves the solution on the plan, so binding that
    same solution again has to register it again or the next invalidation misses the plan."""
    dispatch = table(8, "solA")
    plan = Binding()
    dispatch.bind(plan, "decode", "m", 4, "solA")
    dispatch.invalidate(("implementation", "solA"))
    assert plan.version == 1
    dispatch.bind(plan, "decode", "m", 4, "solA")
    dispatch.invalidate(("implementation", "solA"))
    assert plan.version == 2


def test_reresolving_same_solution_after_invalidation_restores_reverse_edge() -> None:
    """``KernelCatalog.resolve`` must re-attach the reverse edge even when ``solution`` is already
    in ``binding.solutions`` from an earlier bind/resolve before ``invalidate``."""
    cat = KernelCatalog([])
    cat.register(Definition("m", "", "solA"))
    undo1 = cat.register(Implementation(Solution("solA", "m", "m:f"), lambda: 1))
    plan = cat.begin()

    assert cat.resolve("solA")() == 1
    assert plan.version == 0

    undo1()
    assert plan.version == 1
    undo2 = cat.register(Implementation(Solution("solA", "m", "m:f"), lambda: 2))
    assert plan.version == 1

    # Re-resolving on the same binding must restore the reverse edge so the next invalidation hits.
    assert cat.resolve("solA")() == 2
    undo2()
    assert plan.version == 2


def test_resolve_after_optional_bind_does_not_pollute_receipt() -> None:
    """Calling ``resolve`` for a solution already bound under another phase keeps ``receipt`` clean."""
    phase = "optional.graph"
    spec = Dispatch({"locked": True, "limits": {phase: 1}, "entries": {phase: {"fused@1": "z.fused"}}})
    cat = KernelCatalog(["cuda"], dispatch=spec)
    cat.register(Implementation(Solution("z.fused", "fused@1", "m:z", capturable=True, requires=["cuda"]), lambda: 7))
    plan = cat.begin()
    assert cat.optional("fused@1", {}, "auto", "graph") == "z.fused"
    assert cat.resolve("z.fused")() == 7
    assert plan.solutions == {"z.fused"}
    assert [r["phase"] for r in cat.receipt()] == [phase]


def test_repeated_binds_count_once_per_invalidation_and_spare_other_solutions() -> None:
    dispatch = table(8, "solA")
    plan, other = Binding(), Binding()
    for _ in range(3):
        dispatch.bind(plan, "decode", "m", 4, "solA")
    dispatch.bind(other, "decode", "m", 1, "solB")
    dispatch.invalidate(("implementation", "solA"))
    assert (plan.version, other.version) == (1, 0)
    assert plan.solutions == {"solA"} and other.solutions == {"solB"}


@pytest.mark.parametrize("rows", [1, 2])
def test_an_empty_range_of_a_zero_limit_phase_reports_no_bucket(rows: int) -> None:
    """A zero limit installs an empty range, which ``match`` must report as its own LookupError
    instead of indexing the empty tuple."""
    dispatch = table(0, [])
    assert dispatch.ranges["decode", "m"] == ((), ())
    with pytest.raises(LookupError, match=f"no dispatch bucket for decode/m rows={rows}") as caught:
        dispatch.match("decode", "m", rows)
    assert type(caught.value) is LookupError
