"""CPU-only checks of kernel dispatch with overlapping shape constraints."""

from __future__ import annotations

import pytest

from core.contracts.kernels import CAPTURE, Definition, Implementation, Selected, Solution
from core.kernels.dispatch import Dispatch
from core.kernels.unit import KernelCatalog

OP = "moe@1"
REFERENCE = f"reference.{OP}"
FUSED = f"fast.{OP}"
UNFUSED = f"fast.unfused.{OP}"
FIXED = f"fast.unfused.fixed.{OP}"


def catalog(dispatch: Dispatch | None = None, *, reverse: bool = False) -> KernelCatalog:
    cat = KernelCatalog(["accelerator"], dispatch=dispatch)
    cat.register(Definition(OP, "", REFERENCE))
    solutions = (
        Solution(REFERENCE, OP, "m:ref", capturable=True),
        Solution(FUSED, OP, "m:fused", shapes={"wide": [1]}, capturable=True, requires=["accelerator"]),
        Solution(UNFUSED, OP, "m:unfused"),
        Solution(FIXED, OP, "m:fixed", capturable=True, requires=[CAPTURE]),
    )
    for solution in solutions[::-1] if reverse else solutions:
        cat.register(Implementation(solution, lambda name=solution.id: name))
    return cat


@pytest.mark.parametrize("backend", ["auto", "fast"])
@pytest.mark.parametrize("reverse", [False, True])
def test_fused_specialization_wins_in_eager_and_graph(backend: str, reverse: bool) -> None:
    cat = catalog(reverse=reverse)
    for capture, fallback in ((False, UNFUSED), (True, FIXED)):
        assert cat.select(OP, {"wide": 1}, backend, capture=capture) == Selected(FUSED, fallback=False)
        assert cat.select(OP, {"wide": 0}, backend, capture=capture) == Selected(fallback, fallback=False)


def test_dispatch_pins_the_same_kernel_across_graph_modes_or_selects_unfused() -> None:
    table = Dispatch({"locked": True, "limits": {"decode": 1, "graph": 1, "prefill": 1}, "entries": {
        "decode": {OP: FUSED}, "graph": {OP: FUSED}, "prefill": {OP: UNFUSED},
    }})
    cat = catalog(table)
    cat.register(Implementation(Solution(f"other.{OP}", OP, "m:other", capturable=True), lambda: "other"))
    shape = {"wide": 1}
    for phase in ("decode", "graph", "prefill"):
        selected = cat.select(OP, shape, phase=phase, capture=phase == "graph")
        assert cat.resolve(selected.solution)() == (UNFUSED if phase == "prefill" else FUSED)
        assert not selected.fallback
    assert {r["phase"]: r["solution"] for r in cat.receipt()} == {
        "decode": FUSED, "graph": FUSED, "prefill": UNFUSED,
    }
    table.replace("graph", OP, UNFUSED)
    with pytest.raises(LookupError, match="no capturable solution"):
        cat.select(OP, shape, phase="graph", capture=True)
    table.replace("decode", OP, FIXED)
    with pytest.raises(LookupError, match="no solution"):
        cat.select(OP, shape, phase="decode")


@pytest.mark.parametrize("provider,shapes", [("other", {}), ("fast", {"wide": [1]}), ("fast", {"mlp": [1]})])
def test_unordered_alternatives_require_a_pin(provider: str, shapes: dict[str, list[int]]) -> None:
    cat = catalog()
    other = Solution(f"{provider}.alt.{OP}", OP, "m:other", shapes=shapes, capturable=True)
    cat.register(Implementation(other, lambda: "other"))
    with pytest.raises(ValueError, match=r"ambiguous dispatch.*kernels\.dispatch"):
        cat.select(OP, {"wide": 1, "mlp": 1})
