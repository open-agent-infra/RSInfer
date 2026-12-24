"""The kernel catalog: what is computed (definition) and how (solution)
(stage2-contract.md §6, v0-plan 5.11). The schema follows flashinfer-bench's
Definition / Solution.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

import msgspec

type KernelFn = Callable[..., Any]

CAPTURE = "capture"
"""In ``Solution.requires``: the solution runs only in a step replayed from a graph. For a kernel
whose cost follows the captured extent instead of the step's, which an eager step should not pay."""


class Tolerance(msgspec.Struct, frozen=True):
    atol: float = 0.0
    rtol: float = 0.0
    """0 / 0: bitwise equal to the reference."""


class Definition(msgspec.Struct, frozen=True):
    name: str
    """Versioned, e.g. ``attn.paged_decode@1``."""
    doc: str
    reference: str
    """Id of the PyTorch reference solution (registered by ``kernels.reference``). Every
    definition has one; it runs on ``torch_eager`` in CI and is what a solution is tested against."""
    tolerance: Tolerance = Tolerance()
    batch_invariant: bool = False
    """The result for one row does not depend on the other rows of the batch, bit for bit.
    Claimed only where it holds by construction: one torch op over the whole batch may take
    another path or accumulation order for another number of rows."""


class Solution(msgspec.Struct, frozen=True):
    id: str
    """E.g. ``flashinfer.paged_decode``; selection results are by-value deps of a plan. The first
    dot-separated part names the backend the solution belongs to (``reference``, ``flashinfer``,
    ``triton``, ...), the name the backend config keys take (stage2-contract.md §5.5.3)."""
    definition: str
    entry: str
    """``module:function`` inside the kernel unit."""
    library: str = ""
    """Library and version, e.g. ``flashinfer==0.6.14``."""
    shapes: Mapping[str, list[int]] = {}
    """Supported values per shape key (head dims, page sizes, ...); empty = any."""
    capturable: bool = False
    requires: list[str] = []
    """Platform capabilities, e.g. ``sm_100``; ``CAPTURE`` for a solution of captured steps only."""
    process_init: bool = False
    """Needs once-per-process initialization (a reload cannot redo it: restart the process)."""
    cross_machine: bool = False


class Selected(msgspec.Struct, frozen=True):
    solution: str
    fallback: bool
    """True: no solution fits, the reference runs; reported in the plan and the result."""


@dataclass(frozen=True)
class Implementation:
    """What a kernel unit registers for a solution: its description and the function itself.
    The reference of a definition is the solution whose id is ``Definition.reference``."""

    solution: Solution
    fn: KernelFn


class Catalog(Protocol):
    """``kernels.catalog@1``. Kernel units register into it (``ctx.register``); layers ask
    by definition and shape. A selection, once made, is kept by whoever made it (a plan, a
    backend); ``version`` tells it that the registrations changed and its choice may be stale."""

    @property
    def version(self) -> int:
        """Moves with every registration and undo, e.g. a kernel unit's reload."""
        ...

    def register(self, item: Definition | Implementation) -> Callable[[], None]:
        """Add a definition or a solution; the returned undo removes it (a reload re-registers)."""
        ...
    def select(self, definition: str, shape: Mapping[str, int], backend: str = "auto", *,
               capture: bool = False, phase: str = "", rows: int = 1) -> Selected:
        """``auto``: a fitting solution, else the reference (``fallback``). A named backend: one of
        its solutions that fits, or ``LookupError``; never the reference in its place. ``capture``:
        the choice for a step replayed from a graph, among the capturable solutions only (those
        that require ``CAPTURE`` fit only here); ``LookupError`` when there is none."""
        ...
    def optional(self, definition: str, shape: Mapping[str, int], backend: str, phase: str) -> str | None:
        """Return the target's optional solution ID if registered and usable by this backend."""
        ...
    def resolve(self, solution: str) -> KernelFn: ...
    def describe(self, solution: str) -> Solution: ...
    def recording(self) -> AbstractContextManager[set[str]]:
        """The ids of the solutions ``call`` runs inside the scope: what a forward pass uses besides
        the solutions its backends fixed (a plan checks that they are capturable)."""
        ...
    def sources(self, solutions: set[str] | None = None) -> list[str]:
        """The units that registered something: what a plan built from the catalog was built with."""
        ...
