"""Helpers for building toy units and snapshot directories in tests."""

from __future__ import annotations

import json
import textwrap
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from core.common.ids import HostId, ProcId
from core.common.manifest import parse_manifest
from unit.runtime import UnitSpec

events: list[tuple[str, str]] = []
"""Shared log that toy units append to; not an engine module, never purged."""

PROC = ProcId(HostId("host-a"), "worker", 0)


class LeaseOwner:
    """A standalone test owner for kernel tests that instantiate solutions directly."""

    def __init__(self) -> None:
        from core.common.ids import InstanceId, UnitId
        from core.context.resources import Resources

        self.owner = InstanceId(PROC, UnitId("test"), 1)
        self.resources = Resources(None)
        self.cleanup: list[Callable[[], None]] = []

    def retain(self, name: str, layout: Any, factory: Callable[[], Any], close: Callable[[Any], None],
               **kwargs: Any) -> Any:
        from core.context.resources import ResourceKind

        value, release = self.resources.retain(self.owner, name, layout, factory, close,
                                               kwargs.get("kind", ResourceKind.BACKING))
        if release is not None:
            self.cleanup.append(release)
        return value

    def retire(self, name: str, close: Callable[[], None], kind: Any) -> None:
        self.cleanup.append(self.resources.retire(self.owner, name, close, kind))

    def close(self) -> None:
        self.resources.begin(1)
        for release in reversed(self.cleanup):
            release()
        self.cleanup.clear()
        self.resources.finish(1)


def _toml_list(items: list[str]) -> str:
    return "[" + ", ".join(f'"{i}"' for i in items) + "]"


def manifest_toml(
    unit_id: str,
    entry: str,
    *,
    provides: Sequence[str] = (),
    requires: Sequence[str] = (),
    optional: Sequence[str] = (),
    kind: str = "logic",
    process: Sequence[str] = ("worker",),
    config: dict[str, dict[str, Any]] | None = None,
    reads: Sequence[str] = (),
    capabilities: str = "",
    build: str = "",
) -> str:
    lines = [
        "[unit]",
        f'id = "{unit_id}"',
        f'kind = "{kind}"',
        f"process = {_toml_list(list(process))}",
        f'entry = "{entry}"',
        *([f'build = "{build}"'] if build else []),
        "[provides]",
        f"services = {_toml_list(list(provides))}",
        "[requires]",
        f"services = {_toml_list(list(requires))}",
        f"optional = {_toml_list(list(optional))}",
        "[reads]",
        f"config = {_toml_list(list(reads))}",
    ]
    if config:
        lines.append("[config]")
        for key, d in config.items():
            default = d["default"]
            lit = json.dumps(default)
            lines.append(f'"{key}" = {{ type = "{d["type"]}", default = {lit}, binding = "{d.get("binding", "live")}" }}')
    if capabilities:
        lines.append("[capabilities]")
        lines.append(capabilities)
    return "\n".join(lines) + "\n"


def spec(unit_id: str, entry: str, **kw: Any) -> UnitSpec:
    return UnitSpec(parse_manifest(manifest_toml(unit_id, entry, **kw)).unwrap())


def write_tree(root: Path, files: dict[str, str]) -> Path:
    """Write ``{"pkg/mod.py": code}`` under ``root``; package dirs get an ``__init__.py``."""
    for rel, code in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(code))
        d = path.parent
        while d != root:
            init = d / "__init__.py"
            if not init.exists():
                init.write_text("")
            d = d.parent
    return root


GENERIC_UNIT = '''
from tests.framework.support import events


class Service:
    def __init__(self, name, owner):
        self.name = name
        self.owner = owner

    def ping(self):
        return (self.name, str(self.owner))


class Unit:
    def __init__(self, ctx, config):
        self.ctx = ctx
        self.used = {name: ctx.use(name) for name in ctx.manifest.requires.services}
        for name in ctx.manifest.provides.services:
            ctx.provide(name, Service(name, ctx.instance))
        events.append(("load", ctx.id))
        ctx.effect(lambda: (lambda: events.append(("unload", ctx.id))), "log")
'''
"""A unit that uses all its required services and provides all declared ones."""
