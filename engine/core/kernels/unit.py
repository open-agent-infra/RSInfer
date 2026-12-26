"""Worker kernel registration and one-time linking of an offline dispatch table."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any
from weakref import WeakSet

from core.contracts.kernels import CAPTURE, Definition, Implementation, KernelFn, Selected, Solution
from core.kernels.dispatch import Binding, Dispatch
from unit.runtime.registry import Registry, current_instance


class Slot:
    """After the cold link, run is the implementation itself."""

    __slots__ = ("catalog", "name", "run", "shape", "backend", "__weakref__")

    def __init__(self, catalog: KernelCatalog, name: str, shape: Mapping[str, int], backend: str) -> None:
        self.backend = backend
        self.catalog, self.name, self.shape = catalog, name, shape
        self.run: KernelFn = self.link

    def bind(self) -> None:
        selected = self.catalog.select(self.name, self.shape, self.backend)
        self.run = self.catalog.resolve(selected.solution)

    def link(self, *args: Any, **kwargs: Any) -> Any:
        self.bind()
        return self.run(*args, **kwargs)


class KernelCatalog:
    """``kernels.catalog@1``."""

    def __init__(self, capabilities: Sequence[str], *, dispatch: Dispatch | None = None) -> None:
        self.capabilities = frozenset(capabilities)
        self._definitions: Registry[Definition] = Registry("kernels.definitions")
        self._implementations: Registry[Implementation] = Registry("kernels.implementations")
        self.version = 0
        self.dispatch = dispatch or Dispatch({})
        self.binding = Binding()
        self._sources: dict[str, str] = {}
        self._slots: dict[str, WeakSet[Slot]] = {}
        self._trace: set[str] | None = None

    def slot(self, definition: str, *, backend: str = "auto", **shape: int) -> Slot:
        slot = Slot(self, definition, shape, backend)
        self._slots.setdefault(definition, WeakSet()).add(slot)
        if backend == "auto":
            self.dispatch.slots.setdefault(definition, WeakSet()).add(slot)
        return slot

    def begin(self) -> Binding:
        self.binding = Binding()
        self.dispatch.used.clear()
        for slots in self._slots.values():
            for slot in slots:
                slot.bind()
        return self.binding

    def register(self, item: Definition | Implementation) -> Callable[[], None]:
        """Names and ids are unique, so a lookup never depends on the order of registration. A
        reload undoes the old instance's registrations before the new instance registers."""
        if isinstance(item, Definition):
            if any(d.name == item.name for d in self._definitions):
                raise ValueError(f"kernel definition {item.name!r} is already registered")
            undo = self._definitions.register(item)
        else:
            if any(i.solution.id == item.solution.id for i in self._implementations):
                raise ValueError(f"kernel solution {item.solution.id!r} is already registered")
            undo = self._implementations.register(item)
            # An unpinned choice depends on the candidate set, including future additions.
            self.dispatch.invalidate(("candidates", item.solution.definition))
        self._changed(item)
        owner = current_instance()
        name = item.name if isinstance(item, Definition) else item.solution.id
        if owner is not None:
            self._sources[name] = str(owner.unit)

        def undo_and_note() -> None:
            undo()
            self._sources.pop(name, None)
            self._changed(item)
        return undo_and_note

    def _changed(self, item: Definition | Implementation) -> None:
        self.version += 1
        if isinstance(item, Implementation):
            self.dispatch.invalidate(("implementation", item.solution.id))
            name = item.solution.definition
        else:
            name = item.name
            self.dispatch.invalidate(("definition", name))
        for slot in self._slots.get(name, ()):
            slot.run = slot.link

    def sources(self, solutions: set[str] | None = None) -> list[str]:
        """The units that registered something, alternatives an ``auto`` selection passed over included."""
        return sorted({owner for key, owner in self._sources.items() if solutions is None or key in solutions})

    def describe(self, solution: str) -> Solution:
        for i in self._implementations:
            if i.solution.id == solution:
                return i.solution
        raise LookupError(f"no kernel solution {solution!r} is registered")

    @contextmanager
    def recording(self) -> Generator[set[str]]:
        """The ids of the solutions ``call`` runs inside the scope."""
        used: set[str] = set()
        outer, self._trace = self._trace, used
        for slots in self._slots.values():
            for slot in slots:
                slot.run = slot.link
        try:
            yield used
        finally:
            self._trace = outer
            if outer is not None:
                for slots in self._slots.values():
                    for slot in slots:
                        slot.run = slot.link

    def definition(self, name: str) -> Definition:
        for d in self._definitions:
            if d.name == name:
                return d
        raise LookupError(f"no kernel definition {name!r} is registered")

    def definitions(self) -> list[Definition]:
        return sorted(self._definitions, key=lambda d: d.name)

    def solutions(self, definition: str) -> list[str]:
        return sorted(i.solution.id for i in self._implementations if i.solution.definition == definition)

    def _fits(self, impl: Implementation, shape: Mapping[str, int], capture: bool) -> bool:
        s = impl.solution
        have = self.capabilities | {CAPTURE} if capture else self.capabilities
        return ((s.capturable or not capture) and set(s.requires) <= have
                and all(shape.get(k) in allowed for k, allowed in s.shapes.items()))

    @staticmethod
    def _specializes(candidate: Solution, other: Solution) -> bool:
        if candidate.id.partition(".")[0] != other.id.partition(".")[0]:
            return False
        narrow = {key: set(values) for key, values in candidate.shapes.items()}
        broad = {key: set(values) for key, values in other.shapes.items()}
        return narrow != broad and all(key in narrow and narrow[key] <= values for key, values in broad.items())

    def select(self, definition: str, shape: Mapping[str, int], backend: str = "auto", *,
               capture: bool = False, phase: str = "", rows: int = 1) -> Selected:
        d = self.definition(definition)
        phase = phase or ("graph" if capture else "common")
        want = self.dispatch.match(phase, definition, rows) if backend == "auto" else ""
        fitting = [i.solution for i in self._implementations
                   if i.solution.definition == definition and self._fits(i, shape, capture)]
        where = f"{definition} for {dict(shape)} on {sorted(self.capabilities)}"
        if backend != "auto":
            fitting = [s for s in fitting if s.id.partition(".")[0] == backend]
        elif want:
            fitting = [s for s in fitting if s.id == want]
        else:
            fitting = [s for s in fitting if s.id != d.reference] or fitting
        if not want and len(fitting) > 1:
            # Within a backend, a strict shape specialization takes precedence over its fallback.
            fitting = [s for s in fitting if not any(self._specializes(t, s) for t in fitting)]
        if len(fitting) != 1:
            if fitting:
                ids = sorted(s.id for s in fitting)
                raise ValueError(f"ambiguous dispatch for {where} ({phase} {rows}): {ids}; "
                                 "use auto with an explicit kernels.dispatch entry")
            source = f"backend {backend!r} has " if backend != "auto" else ""
            raise LookupError(f"{source}no {'capturable ' if capture else ''}solution of {where} ({phase} {rows}: {want})")
        solution = fitting[0].id
        self.dispatch.readers.setdefault(("definition", definition), WeakSet()).add(self.binding)
        if not want:
            self.dispatch.readers.setdefault(("candidates", definition), WeakSet()).add(self.binding)
        self.dispatch.bind(self.binding, phase if backend == "auto" else phase + "." + backend, definition, rows, solution)
        if self._trace is not None:
            self._trace.add(solution)
        return Selected(solution, fallback=backend == "auto" and not want and solution == d.reference)

    def optional(self, definition: str, shape: Mapping[str, int], backend: str, phase: str) -> str | None:
        """Link one explicitly declared fusion or workspace, even without a reference kernel."""
        table = f"optional.{phase}"
        if (table, definition) not in self.dispatch.ranges:
            return None
        want = self.dispatch.match(table, definition, 1)
        if backend not in ("auto", want.partition(".")[0]):
            return None
        for impl in self._implementations:
            if impl.solution.id != want:
                continue
            if impl.solution.definition != definition:
                raise ValueError(f"{want} does not implement {definition}")
            if self._fits(impl, shape, phase == "graph"):
                self.dispatch.bind(self.binding, table, definition, 1, want)
                return want
        return None

    def receipt(self) -> list[dict[str, Any]]:
        return [{"phase": phase, "definition": name, "through": rows, "solution": solution,
                 "revision": self.dispatch.revisions.get(self._sources.get(solution, ""), self.describe(solution).library)}
                for (phase, name, rows), solution in sorted(self.dispatch.used.items())]

    def resolve(self, solution: str) -> KernelFn:
        for i in self._implementations:
            if i.solution.id == solution:
                if solution not in self.binding.solutions:
                    self.dispatch.bind(self.binding, "common", i.solution.definition, 1, solution)
                else:
                    self.dispatch.watch(self.binding, solution)
                return i.fn
        raise LookupError(f"no kernel solution {solution!r} is registered")

    def call(self, definition: str, shape: Mapping[str, int], *args: Any, **kwargs: Any) -> Any:
        """One-shot diagnostic call. Serving callers retain a slot or a complete phase table."""
        return self.resolve(self.select(definition, shape).solution)(*args, **kwargs)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        devices = ctx.platform.devices()
        self.catalog = KernelCatalog(devices[0].capabilities if devices else [],
                                     dispatch=Dispatch(config["kernels.dispatch"]))
        ctx.provide("kernels.catalog@1", self.catalog)
