"""The unit manifest, ``unit.toml`` (doc/specs/README.md, "单元清单").

The manifest is read without importing unit code, so static checks and identity
computation never execute anything.
"""

from __future__ import annotations

import re
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal

import msgspec

from core.common.ids import UnitId
from core.common.result import Diagnostic, Failed, Ok, Result, diag, fail

UnitKind = Literal["logic", "state"]
Binding = Literal["live", "plan", "startup"]
ConfigType = Literal["int", "float", "str", "bool", "list", "dict", "any"]
ActionName = str
"""Named by the unit that offers and runs it (``ctx.on_action``); the framework keeps no list of
them (modules.html P4). State units offer actions on their contents: ``refit`` (new contents, same
layout), ``grow`` (more capacity, same addresses), ``relocate`` (move contents within the same
version: EPLB moves experts between ranks), ``invalidate`` (drop the contents). Carrying contents
to a new version of the unit's code is ``[state] migrate`` (doc/specs/state-changes.md). Logic
units offer others, e.g. ``drain`` from the scheduler logic that holds the requests
(state-changes.md §5)."""

# Matched with ``fullmatch``: ``$`` also matches before a trailing newline.
_SERVICE_RE = re.compile(r"[a-z][a-z0-9_]*(\.[a-z0-9_]+)*@[0-9]+")
_UNIT_ID_RE = re.compile(r"[a-z][a-z0-9_]*(\.[a-z0-9_]+)*")
_ACTION_RE = re.compile(r"[a-z][a-z0-9_]*")
_ENTRY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*")


def is_service_name(name: str) -> bool:
    """Service names carry an interface version: ``"sched.chunk_policy@1"``."""
    return _SERVICE_RE.fullmatch(name) is not None


def native_module(name: str) -> str:
    """Map snapshot-relative extension paths (including ABI tags) to import names."""
    if not name.endswith((".so", ".pyd")):
        return name
    directory, _, file = name.rpartition("/")
    return (directory.replace("/", ".") + "." if directory else "") + file.partition(".")[0]


class UnitSection(msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True):
    """The entry point and its optional ahead-of-reload build step."""

    id: UnitId
    kind: UnitKind
    process: list[str]
    """Process roles this unit is installed in."""
    entry: str
    """``"module:Class"``."""
    build: str = ""
    """``"module:function"``, optional: what is slow to make for this unit (a native extension
    compiled into a cache), made ahead of its load. When a change reloads the unit, or adds it to a
    process that already serves, the function runs from the change's code in a process of its own
    while the engine serves (the prepare phase), and the load at the pause finds it made
    (``core.change.participant``, change.md §4.6). Its exit status is the outcome."""

    build_inputs: list[str] = []
    """Package-relative paths and globs. The assembler projects them into the source snapshot."""

    @property
    def entry_module(self) -> str:
        return self.entry.partition(":")[0]

    @property
    def entry_class(self) -> str:
        return self.entry.partition(":")[2]

    @property
    def build_module(self) -> str:
        """The module of ``build``; ``""`` without a build step."""
        return self.build.partition(":")[0]


class Provides(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    services: list[str] = []


class Requires(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    services: list[str] = []
    """Required: the unit stays PENDING until all of them are provided."""
    optional: list[str] = []
    """Optional: fetched with ``ctx.get()``, may be ``None``."""


class ConfigKeyDecl(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """A config key owned by this unit; only the owner declares the default."""

    type: ConfigType
    default: Any
    binding: Binding
    doc: str = ""


class Reads(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    config: list[str] = []
    """Config keys owned by other units that this unit reads."""


class Capabilities(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    accept_config: bool = False
    """Can take new config values in place (``ctx.on_config``)."""
    actions: list[ActionName] = []
    """The actions the unit offers, by its own names. Only a state unit's actions may be asked
    for by a ``StateRequest`` (checked by ``core.deps``); ``core.deps`` plans the others itself,
    e.g. ``drain`` (state-changes.md §5.1)."""
    graph_capturable: bool = False
    """Kernel solutions only: may be recorded into a graph."""
    collective: bool = False
    """This unit binds a group whose ranks must cross the execute barrier together."""
    captures_graph: bool = False
    """Plan units only: may call ``platform.graph()``."""
    native_extensions: list[str] = []
    """Native modules (``.so``) this unit loads; changing them restarts the process."""
    changes_kv_numerics: bool = False


class StateSection(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    drain_on_reload: bool = True
    migrate: str = ""
    """``"module:function"`` migrating state from the previous version."""


class UnitManifest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    unit: UnitSection
    provides: Provides = Provides()
    requires: Requires = Requires()
    config: dict[str, ConfigKeyDecl] = {}
    reads: Reads = Reads()
    capabilities: Capabilities = Capabilities()
    state: StateSection | None = None

    @property
    def id(self) -> UnitId:
        return self.unit.id

    def readable_keys(self) -> set[str]:
        return set(self.config) | set(self.reads.config)


def check_manifest(m: UnitManifest) -> list[str]:
    """Structural checks that do not need other manifests. Returns problems."""
    problems: list[str] = []
    if not _UNIT_ID_RE.fullmatch(m.unit.id):
        problems.append(f"bad unit id {m.unit.id!r}")
    if not _ENTRY_RE.fullmatch(m.unit.entry):
        problems.append(f"bad entry {m.unit.entry!r}; expected 'module:Class'")
    if m.unit.build and not _ENTRY_RE.fullmatch(m.unit.build):
        problems.append(f"bad build {m.unit.build!r}; expected 'module:function'")
    for pattern in m.unit.build_inputs:
        if (not pattern or Path(pattern).is_absolute() or ".." in Path(pattern).parts
                or "\\" in pattern or "\0" in pattern or pattern == "."
                or any("**" in part and part != "**" for part in Path(pattern).parts)):
            problems.append(f"invalid package-relative build input {pattern!r}")
    if not m.unit.process:
        problems.append("unit.process is empty")
    for name in [*m.provides.services, *m.requires.services, *m.requires.optional]:
        if not is_service_name(name):
            problems.append(f"bad service name {name!r}; expected 'name@version'")
    overlap = set(m.requires.services) & set(m.requires.optional)
    if overlap:
        problems.append(f"services both required and optional: {sorted(overlap)}")
    self_dep = set(m.provides.services) & (set(m.requires.services) | set(m.requires.optional))
    if self_dep:
        problems.append(f"unit requires its own services: {sorted(self_dep)}")
    for key in set(m.config) & set(m.reads.config):
        problems.append(f"config key {key!r} both owned and read-only")
    if m.unit.kind == "logic" and m.state is not None:
        problems.append("[state] is only allowed on state units")
    for name in m.capabilities.actions:
        if not _ACTION_RE.fullmatch(name):
            problems.append(f"bad action name {name!r}; expected lowercase letters, digits and '_'")
    for key, decl in m.config.items():
        if not check_value_type(decl.type, decl.default):
            problems.append(f"default of {key!r} is not of type {decl.type}")
    return problems


def check_value_type(type_: ConfigType, value: Any) -> bool:
    """Strict: ``True`` is not an int, ``1`` is not a float."""
    match type_:
        case "int":
            return type(value) is int
        case "float":
            return type(value) is float
        case "str":
            return type(value) is str
        case "bool":
            return type(value) is bool
        case "list":
            return type(value) is list
        case "dict":
            return type(value) is dict
        case "any":
            return True


def parse_manifest(text: str, *, source: str = "<string>") -> Result[UnitManifest]:
    try:
        raw = tomllib.loads(text)
        m = msgspec.convert(raw, UnitManifest)
    except (tomllib.TOMLDecodeError, msgspec.ValidationError) as e:
        return fail("manifest", "parse", str(e), subject=source, code="manifest.invalid")
    problems = check_manifest(m)
    if problems:
        return Failed(
            [diag("manifest", "parse", p, subject=source, code="manifest.invalid") for p in problems]
        )
    return Ok(m)


def load_manifest(path: Path) -> Result[UnitManifest]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as e:
        return fail("manifest", "parse", str(e), subject=str(path), code="manifest.invalid")
    return parse_manifest(text, source=str(path))


MANIFEST_FILE = "unit.toml"


def build_files(root: Path, directory: Path, unit: UnitSection) -> set[Path]:
    """Resolve in the immutable snapshot. Loose units own their directory as a package."""
    if not unit.build_inputs:
        return set()
    index = directory / "build.inputs"
    if not index.is_file():
        return {p for pattern in unit.build_inputs for p in directory.glob(pattern)
                if p.is_file() and "__pycache__" not in p.parts}

    lines = index.read_text().splitlines()
    if len(lines) < 2:
        raise ValueError("invalid build input index")
    mount, assets, *owners = lines
    if any(not x.strip() or Path(x).is_absolute() or ".." in Path(x).parts for x in (mount, assets, *owners)):
        raise ValueError("invalid build input mount")
    owned = tuple(root / name for name in owners)
    files: set[Path] = set()
    for pattern in unit.build_inputs:
        # A package-wide wildcard can match both sides of the units mount.
        paths = (root / assets).glob(pattern)
        files.update(p for p in paths if p.is_file() and "__pycache__" not in p.parts)
        parts = Path(pattern).parts
        for segment in Path(mount).parts:
            if parts and parts[0] == "**":
                break
            if not parts or not fnmatchcase(segment, parts[0]):
                parts = ()
                break
            parts = parts[1:]
        if not parts:
            continue
        for file in root.glob("/".join(parts)):
            # Shared namespaces can contain units and loose sources from several packages.
            if file.is_file() and "__pycache__" not in file.parts and any(file.is_relative_to(d) for d in owned):
                files.add(file)
    return files


def discover(root: Path) -> tuple[list[UnitManifest], list[Diagnostic]]:
    """Every ``unit.toml`` under a code root, read without importing anything. The control
    plane uses it to load its own units; ``core.manifest`` does the full checks."""
    manifests: list[UnitManifest] = []
    problems: list[Diagnostic] = []
    for path in sorted(root.rglob(MANIFEST_FILE)):
        r = load_manifest(path)
        if isinstance(r, Failed):
            problems += r.diagnostics
        else:
            manifests.append(r.value)
    return manifests, problems
