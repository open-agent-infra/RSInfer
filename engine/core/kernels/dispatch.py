"""Immutable target-local dispatch ranges. No runtime benchmarking or provider ordering."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from typing import Any
from weakref import WeakSet


class Binding:
    """One replay pool or independently executable plan and its reverse edges."""

    def __init__(self) -> None:
        self.version = 0
        self.solutions: set[str] = set()


class Dispatch:
    """Rows refer to synchronized decode capacity, or effective prefill tokens."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        self.target: dict[str, Any] = spec.get("target", {})
        self.locked = bool(spec.get("locked"))
        self.revisions: dict[str, str] = spec.get("revisions", {})
        self.limits: dict[str, int] = spec.get("limits", {})
        self.ranges: dict[tuple[str, str], tuple[tuple[int, ...], tuple[str, ...]]] = {}
        self.readers: dict[tuple[str, str], WeakSet[Binding]] = {}
        self.cells: dict[tuple[str, str, int], WeakSet[Binding]] = {}
        self.slots: dict[str, WeakSet[Any]] = {}
        self.used: dict[tuple[str, str, int], str] = {}
        for phase, definitions in spec.get("entries", {}).items():
            for name, entries in definitions.items():
                self._install(phase, name, entries)

    def _install(self, phase: str, name: str, entries: str | Sequence[Sequence[Any]]) -> None:
        last = self.limits[phase]
        rows = [(1, last, entries)] if isinstance(entries, str) else entries
        end = 0
        bounds: list[int] = []
        solutions: list[str] = []
        for lo, hi, solution in rows:
            if type(lo) is not int or type(hi) is not int or lo != end + 1 or hi < lo or not solution:
                raise ValueError(f"dispatch gap or overlap: {phase}/{name} after {end}: {lo}..{hi}")
            bounds.append(hi)
            solutions.append(solution)
            end = hi
        if end != last:
            raise ValueError(f"incomplete dispatch: {phase}/{name} covers {end} of {last}")
        self.ranges[phase, name] = (tuple(bounds), tuple(solutions))

    def buckets(self, phase: str, names: Sequence[str]) -> tuple[int, ...]:
        bounds = {n for name in names for n in self.ranges.get((phase, name), ((), ()))[0]}
        return tuple(sorted(bounds)) or (self.limits.get(phase, 1),)

    def match(self, phase: str, name: str, rows: int) -> str:
        entry = self.ranges.get((phase, name))
        if entry is None:
            if self.locked:
                raise LookupError(f"missing dispatch entry: {phase}/{name} on {self.target}")
            return ""
        ends, solutions = entry
        if not ends or not 1 <= rows <= ends[-1]:
            raise LookupError(f"no dispatch bucket for {phase}/{name} rows={rows}")
        return solutions[bisect_left(ends, rows)]

    def watch(self, plan: Binding, solution: str) -> None:
        """Register ``plan`` on ``solution``'s reverse edge; idempotent and safe after ``invalidate``."""
        plan.solutions.add(solution)
        self.readers.setdefault(("implementation", solution), WeakSet()).add(plan)

    def bind(self, plan: Binding, phase: str, name: str, rows: int, solution: str) -> None:
        self.used[phase, name, rows] = solution
        self.watch(plan, solution)
        self.cells.setdefault((phase, name, rows), WeakSet()).add(plan)

    def invalidate(self, key: tuple[str, str]) -> None:
        for plan in self.readers.pop(key, ()):
            plan.version += 1

    def replace(self, phase: str, name: str, entries: str | Sequence[Sequence[Any]]) -> None:
        current = {key: self.match(*key) for key in self.cells if key[:2] == (phase, name)}
        self._install(phase, name, entries)
        for key, solution in current.items():
            if self.match(*key) != solution:
                if phase == "common" and key[2] == 1:
                    for slot in self.slots.get(name, ()):
                        slot.run = slot.link
                for plan in self.cells.pop(key):
                    plan.version += 1
