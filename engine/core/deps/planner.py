"""From a change-set to an action plan (doc/specs/control-plane.md §4).

Answers "what must move because of this change, and how": the cheapest rung of
the action ladder (modules.html ③ §3) that is still correct, for every process.
It never executes anything; ``apply --dry-run`` returns exactly what it builds.
When it cannot tell, it picks the more expensive action and says so in ``notes``.

A change applies to an empty engine (doc/specs/empty-apply.md): unless it only sets live config
keys, every unit of a process changed in place that holds requests (it declares the action
``drain``) empties its part of the engine first, as the change asks when it finds requests there
(``ChangeMeta.when_busy``). So a reload may rebuild state units: nothing is in them. ``gate``
says whether the units of that process are the only ones draining: then nothing in front of them
closes a door, and they stop taking requests themselves once empty (a scheduler with no frontend).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import msgspec

from core.change.state import IdentityManifest
from core.change.types import EMPTY, ActionPlan, ChangeSet, ProcActions, UnitAction
from core.common.framework import FrameworkModules
from core.common.ids import ProcId, UnitId
from core.common.manifest import ConfigKeyDecl, UnitSection, native_module
from core.common.result import Diagnostic, Failed, Ok, Result, diag
from core.context.config import config_entries
from core.sourcetree import Tree, module_of
from core.supervisor.protocol import ProcIntrospection
from core.supervisor.topology import DesiredProc, Topology, desired_procs
from unit.runtime.imports import ImportGraph
from unit.runtime.types import ProcessPlan, ReloadPlan, UnitSpec

COMPONENT = "core.deps"
CONTROL_ROLE = "control"
NATIVE_SUFFIXES = (".so", ".pyd")
DRAIN = "drain"
"""The action of the units that hold requests: they empty the engine before a change."""
FORCE_DRAIN_S = 10.0
"""With ``when_busy = "force"``: how long the steps in flight of the ended requests may take."""


@dataclass
class World:
    """Everything a plan is derived from."""

    cs: ChangeSet
    base: IdentityManifest
    new: IdentityManifest
    base_tree: Tree | None
    new_tree: Tree
    running: dict[ProcId, ProcIntrospection]
    """Processes that take part in place (RUNNING), as they described themselves."""
    control: ProcIntrospection | None
    framework: FrameworkModules
    notes: list[str] = field(default_factory=list[str])


def plan(w: World) -> Result[ActionPlan]:
    topo = w.new.topology
    if topo is None:
        return Failed([diag(COMPONENT, "plan", "the system has no topology", code="deps.no_topology")])
    graph = ImportGraph(w.new_tree.modules)
    for source in w.new_tree.units.values():
        modules = graph.imports_closure(_roots(source.manifest.unit))
        paths = source.inputs | {"engine/" + w.new_tree.modules[m].relative_to(w.new_tree.root).as_posix()
                                 for m in modules if m in w.new_tree.modules}
        data = [(p, w.new.files[p]) for p in sorted(paths) if p in w.new.files]
        source.code_digest = hashlib.sha256(msgspec.msgpack.encode(data)).hexdigest()[:24]
    if w.cs.source == "startup" or w.base_tree is None:
        return Ok(ActionPlan(spawn=[_process_plan(d.proc, d.units, w.new_tree, w.new.config, topo)
                                    for d in _desired(w.new_tree, topo).values()], topology=topo))
    changed_paths = sorted(p for p in {*w.base.files, *w.new.files} if w.base.files.get(p) != w.new.files.get(p))
    # modified or deleted; a new file changes nothing that runs (new units are added, not reloaded)
    changed_modules = sorted({m for p in changed_paths if p in w.base.files and (m := module_of(p)) is not None})
    framework = [m for m in changed_modules if w.framework.contains(m)]
    if framework or "engine/framework.toml" in changed_paths:
        changed = framework or ["framework.toml"]
        return Ok(ActionPlan(restart_engine=True, notes=[f"framework modules changed: {changed}"]))
    bad = _check_state_requests(w)
    if bad:
        return Failed(bad)

    p = _Planner(w, changed_paths, changed_modules, graph)
    old_topo = w.base.topology or topo
    want = _desired(w.new_tree, topo)
    had = _desired(w.base_tree, old_topo)
    procs: list[ProcActions] = []
    spawn: list[ProcessPlan] = []
    stop: list[ProcId] = []
    leads = {r.name for r in topo.roles if r.leads_epochs}
    for proc in sorted(w.running):
        if proc not in want:
            stop.append(proc)
            continue
        d = want[proc]
        after = _process_plan(proc, d.units, w.new_tree, w.new.config, topo)
        why = p.restart_reason(proc, d, had.get(proc), old_topo, topo)
        if why:
            w.notes.append(f"{proc}: restart ({why})")
            procs.append(ProcActions(proc, restart=after, leads_epochs=proc.role in leads))
        else:
            procs.append(p.in_place(w.running[proc], d.units, after, leads_epochs=proc.role in leads))
    for proc in sorted(want):
        if proc not in w.running:
            spawn.append(_process_plan(proc, want[proc].units, w.new_tree, w.new.config, topo))
    control: ProcActions | None = None
    if w.control is not None:
        units = w.new_tree.role_units(topo, CONTROL_ROLE)
        if p.natives_touch(units) or p.natives_touch([UnitId(u.unit) for u in w.control.units]):
            return Ok(ActionPlan(restart_engine=True, notes=["a native extension of a control-plane unit changed"]))
        c = p.in_place(w.control, units, _process_plan(w.control.proc, units, w.new_tree, w.new.config, topo))
        if c.reload is not None or c.config or c.stage or c.actions:
            control = c
    drain_timeout: float | None = None
    live_only = not (spawn or stop or control is not None or w.cs.state or w.cs.topology is not None) and all(
        pa.restart is None and pa.reload is None and not pa.stage and not pa.actions
        and all(p.binding(k) == "live" for k in pa.config) for pa in procs)
    if not live_only:
        procs = [p.with_drain(pa) for pa in procs]
        if sum(1 for pa in procs if pa.drain) == 1:  # no unit in front of it closes a door
            procs = [msgspec.structs.replace(pa, drain=[msgspec.structs.replace(a, args={**a.args, "gate": True})
                                                        for a in pa.drain]) for pa in procs]
        if any(pa.drain for pa in procs):
            mode = w.cs.meta.when_busy
            drain_timeout = w.cs.meta.wait_s if mode == "wait" else FORCE_DRAIN_S if mode == "force" else None
            what = {"refuse": "refuse the change", "wait": "wait until they end", "force": "end them"}[mode]
            w.notes.append(f"the engine must be empty first; if requests are in it: {what} (doc/specs/empty-apply.md)")
    return Ok(ActionPlan(procs=procs, control=control, spawn=spawn, stop=stop,
                         topology=topo if w.cs.topology is not None else None, drain_timeout_s=drain_timeout,
                         notes=w.notes))


def _desired(tree: Tree, topo: Topology) -> dict[ProcId, DesiredProc]:
    """The topology's processes, with role units resolved against ``tree`` (manifests decide when a role
    lists none)."""
    out: dict[ProcId, DesiredProc] = {}
    for proc, d in desired_procs(topo).items():
        out[proc] = DesiredProc(proc, tree.role_units(topo, proc.role), d.gpus, d.env, d.rank,
                                d.platform, d.platform_options)
    return out


def _process_plan(proc: ProcId, units: list[UnitId], tree: Tree, values: dict[str, Any], topo: Topology) -> ProcessPlan:
    """What a process is: its units and the config keys they own or read, with this system's values."""
    config = config_entries([tree.units[u].manifest for u in units], [s.manifest for s in tree.units.values()],
                            values)
    specs = [UnitSpec(tree.units[u].manifest, tree.units[u].code_digest) for u in sorted(units)]
    collective = (topo.mesh.size > 1 and any(r.name == proc.role and r.per_rank for r in topo.roles)
                  and any(s.manifest.capabilities.collective for s in specs))
    return ProcessPlan(proc, EMPTY, specs, config, collective=collective)


def _owners(tree: Tree) -> dict[str, tuple[UnitId, ConfigKeyDecl]]:
    return {key: (uid, decl) for uid, s in tree.units.items() for key, decl in s.manifest.config.items()}


def _check_state_requests(w: World) -> list[Diagnostic]:
    out: list[Diagnostic] = []
    for r in w.cs.state:
        s = w.new_tree.units.get(r.unit)
        if s is None or s.manifest.unit.kind != "state":
            out.append(diag(COMPONENT, "plan", f"{r.unit} is not a state unit", subject=r.unit,
                            code="deps.bad_state_request"))
        elif r.action not in s.manifest.capabilities.actions:
            out.append(diag(COMPONENT, "plan", f"{r.unit} does not offer {r.action!r} "
                            f"(capabilities.actions: {s.manifest.capabilities.actions})", subject=r.unit,
                            code="deps.bad_state_request"))
    return out


def _roots(unit: UnitSection) -> list[str]:
    """Where a unit's code starts: its entry module, and its build step's."""
    return [unit.entry_module, *([unit.build_module] if unit.build else [])]


class _Planner:
    def __init__(self, w: World, changed_paths: list[str], changed_modules: list[str], graph: ImportGraph) -> None:
        assert w.base_tree is not None
        self.w = w
        self.base_tree = w.base_tree
        self.changed_paths = changed_paths
        self.changed = set(changed_modules)
        for uid in sorted(w.base_tree.units.keys() & w.new_tree.units.keys()):
            old, new = w.base_tree.units[uid], w.new_tree.units[uid]
            touched = (old.inputs | new.inputs).intersection(changed_paths) | (old.inputs ^ new.inputs)
            if touched:
                # Re-import loaders too: __file__ and module-local caches belong to the old snapshot.
                for source in (old, new):
                    self.changed.update(source.modules)
                    self.changed.update(_roots(source.manifest.unit))
                    self.changed.update(m for p in source.inputs if (m := module_of(p)) is not None)
                w.notes.append(f"{uid}: build inputs changed: {sorted(touched)}")
        self.new_graph = graph
        self.base_graph = ImportGraph(w.base_tree.modules)
        self.owners = _owners(w.new_tree)

    def binding(self, key: str) -> str:
        owner = self.owners.get(key)
        return owner[1].binding if owner is not None else "startup"

    # ------------------------------------------------------------- code

    def code_changed(self, uid: UnitId) -> bool:
        """Its manifest changed, or its code imports (transitively) a changed module: the code its
        entry imports, and its build step's (``[unit] build``), which may import what the entry
        does not (the source of what it compiles), and runs again when it changed."""
        new, old = self.w.new_tree.units.get(uid), self.base_tree.units.get(uid)
        if new is None or old is None or new.manifest != old.manifest:
            return True
        closure = self.new_graph.imports_closure(_roots(new.manifest.unit)) | \
            self.base_graph.imports_closure(_roots(old.manifest.unit))
        return bool(closure & self.changed)

    def stageable(self, uid: UnitId) -> bool:
        """New units load during prepare unless they import a changed module (unit-runtime.md §6.3)."""
        s = self.w.new_tree.units[uid]
        return not (self.new_graph.imports_closure([s.manifest.unit.entry_module]) & self.changed)

    def staging(self, intro: ProcIntrospection, added: list[UnitId], target: set[UnitId],
                changed_keys: dict[str, Any]) -> tuple[list[UnitId], dict[UnitId, str]]:
        """Which new units load during prepare (rung 0); the others are added inside the reload at the
        safe point, which declares new keys and applies new values before it builds them. A unit loads
        early only if what it needs is ready then: its code imports no changed module, every key it
        owns or reads is declared with its final value, and every service it uses is provided: by the
        units running now, as they are now, or by new units loaded with it. Returns the early units and
        why each other one waits."""
        declared = set(intro.config)
        here = [UnitId(u.unit) for u in intro.units]
        provided_now = {name for u in here for name in self._provides_now(u)}
        staying = {u for u in here if u in target}  # their candidate versions serve once the reload ran
        early = {u for u in added if self.stageable(u)}
        why = {u: "it imports changed code" for u in added if u not in early}
        while True:  # deferring one unit can defer those that need it
            late = {u: r for u in sorted(early) if (r := self._not_ready(u, early, declared, changed_keys,
                                                                          provided_now, set(why) | staying))}
            if not late:
                return sorted(early), why
            early -= set(late)
            why.update(late)

    def _not_ready(self, uid: UnitId, early: set[UnitId], declared: set[str], changed_keys: dict[str, Any],
                   provided_now: set[str], after_reload: set[UnitId]) -> str:
        """Why ``uid`` cannot be built during prepare, or ``""``. ``after_reload``: the units whose
        services exist only once the reload ran: new units added in it, and the units running now,
        whose candidate versions may provide services their running versions do not."""
        m = self.w.new_tree.units[uid].manifest
        taken = sorted(k for k in m.config if k in declared)
        if taken:
            return f"it owns {taken}, declared here by another unit until the reload"
        taken_services = sorted(name for name in m.provides.services if name in provided_now)
        if taken_services:
            return f"it provides {taken_services}, provided here by another unit until the reload"
        setting = sorted(k for k in m.reads.config if k in changed_keys)
        if setting:
            return f"it reads {setting}, which this change sets"
        undeclared = sorted(k for k in m.reads.config if k not in declared
                            and (k not in self.owners or self.owners[k][0] not in early))
        if undeclared:
            return f"it reads {undeclared}, which only the reload declares here"
        needs = sorted(name for name in [*m.requires.services, *m.requires.optional]
                       if name not in provided_now and not any(name in self._provides_new(u) for u in early)
                       and any(name in self._provides_new(u) for u in after_reload))
        if needs:
            return f"it uses {needs}, provided only once the reload ran"
        return ""

    def _provides_now(self, uid: UnitId) -> list[str]:
        """Services a running unit provides now: its version in the running identity's tree."""
        s = self.base_tree.units.get(uid)
        return list(s.manifest.provides.services) if s is not None else []

    def _provides_new(self, uid: UnitId) -> list[str]:
        """Services a unit provides after the change: a new unit, or the candidate version of a running one."""
        s = self.w.new_tree.units.get(uid)
        return list(s.manifest.provides.services) if s is not None else []

    def with_drain(self, pa: ProcActions) -> ProcActions:
        """``pa`` with a ``drain`` for each of its running units that holds requests. A process
        restarted takes no part in place, so it drains nothing: the gate in front of it does."""
        if pa.restart is not None:
            return pa
        units = sorted(UnitId(u.unit) for u in self.w.running[pa.proc].units
                       if (s := self.base_tree.units.get(UnitId(u.unit))) is not None
                       and DRAIN in s.manifest.capabilities.actions)
        args = {"mode": self.w.cs.meta.when_busy, "gate": False}
        return msgspec.structs.replace(pa, drain=[UnitAction(u, DRAIN, dict(args)) for u in units]) if units else pa

    def natives_touch(self, units: list[UnitId]) -> bool:
        changed = {p.removeprefix("engine/") for p in self.changed_paths}
        modules = {native_module(p) for p in changed if p.endswith(NATIVE_SUFFIXES)}
        for uid in units:
            for tree in (self.w.new_tree, self.base_tree):
                s = tree.units.get(uid)
                if s is None:
                    continue
                declared = set(s.manifest.capabilities.native_extensions)
                own = {p for p in changed if p.endswith(NATIVE_SUFFIXES)
                       and (tree.root / p).resolve().is_relative_to(s.directory.resolve())}
                if declared & changed or declared & modules or own:
                    return True
        return False

    def restart_reason(self, proc: ProcId, want: DesiredProc, had: DesiredProc | None, old: Topology,
                       new: Topology) -> str:
        if had is None:
            return "it is not part of the topology it was started for"
        if want.rank is not None and old.mesh != new.mesh:
            return f"the mesh changed {old.mesh.dims} -> {new.mesh.dims}"
        if (want.gpus, want.env, want.rank) != (had.gpus, had.env, had.rank):
            return "its placement changed"
        if (want.platform, want.platform_options) != (had.platform, had.platform_options):
            return f"its platform changed {had.platform} {had.platform_options} -> " \
                   f"{want.platform} {want.platform_options}"
        if self.natives_touch(sorted({*want.units, *(UnitId(u.unit) for u in self.w.running[proc].units)})):
            return "a native extension it loads changed; it cannot be unloaded"
        return ""

    # ---------------------------------------------------------- in place

    def in_place(self, intro: ProcIntrospection, units_after: list[UnitId], after: ProcessPlan, *,
                 leads_epochs: bool = False) -> ProcActions:
        w = self.w
        before = {UnitId(u.unit) for u in intro.units}
        target = set(units_after)
        removed = before - target
        added = sorted(target - before)
        reload = {u for u in before & target if self.code_changed(u)}
        # Reload staying units whose optional services appear, disappear, or change provider set
        # so they rebind (e.g. frontend.http / core.sched / executors.pytorch / core.state.alloc
        # when hot-installing or removing pd-disagg or hicache).
        opt_changed_services: set[str] = set()
        for u in added:
            opt_changed_services.update(self._provides_new(u))
        for u in removed:
            opt_changed_services.update(self._provides_now(u))
        for u in before & target:
            opt_changed_services.update(set(self._provides_now(u)) ^ set(self._provides_new(u)))
        if opt_changed_services:
            for u in sorted(before & target):
                if u in reload:
                    continue
                opt_new = set(w.new_tree.units[u].manifest.requires.optional)
                old_s = self.base_tree.units.get(u)
                opt_old = set(old_s.manifest.requires.optional) if old_s is not None else set()
                hit = sorted((opt_new | opt_old) & opt_changed_services)
                if hit:
                    reload.add(u)
                    w.notes.append(f"{intro.proc}: {u} reloads to rebind optional service(s) {hit}")
        new_values = {k: e.value for k, e in after.config.items()}
        changed_keys = {k: v for k, v in new_values.items() if k in intro.config and intro.config[k] != v}
        new_keys = {k: v for k, v in new_values.items() if k not in intro.config}

        actions: list[UnitAction] = []
        rebuild: dict[tuple[UnitId, str], tuple[str, set[str]]] = {}
        for r in intro.reads:
            if r.key not in changed_keys or r.unit in reload or r.unit in removed:
                continue
            if r.phase == "plan_build":
                art = next((a for a in intro.artifacts if a.owner == r.unit and a.name == r.artifact), None)
                if art is None:
                    w.notes.append(f"{intro.proc}: {r.unit} built {r.artifact!r} from {r.key!r} but did not "
                                   "register it; reloading it")
                    reload.add(r.unit)
                elif not art.rebuild:
                    reload.add(r.unit)
                else:
                    rebuild.setdefault((art.owner, art.name), (art.rebuild, set()))[1].add(r.key)
            elif r.hooked and self.binding(r.key) != "startup":
                pass  # rung 1: it takes the new value in place (ctx.on_config)
            else:
                reload.add(r.unit)  # rung 2: a startup key, or read without a hook
        # Take the fixed point first. Registration order is unrelated to graph dependency order.
        joins = {s for u in added for s in w.new_tree.units[u].manifest.requires.services}
        while True:
            before_count = len(reload)
            for a in intro.artifacts:
                if a.owner in reload or a.owner in removed or a.rebuild:
                    continue
                if (set(a.config).intersection(changed_keys) or set(a.units) & (reload | removed)
                        or any(joins.intersection(self._provides_new(u)) for u in a.units)):
                    reload.add(a.owner)
            if len(reload) == before_count:
                break
        for a in intro.artifacts:
            if a.rebuild and (set(a.units) & (reload | removed) or set(a.config).intersection(changed_keys)):
                rebuild.setdefault((a.owner, a.name), (a.rebuild, set()))[1].update(set(a.config) & changed_keys.keys())
        for (owner, name), (action, keys) in sorted(rebuild.items()):
            if owner in reload or owner in removed:
                continue
            actions.append(UnitAction(owner, action, {"artifact": name,
                                                      "config": {k: changed_keys[k] for k in sorted(keys)}}))
        for r in w.cs.state:
            if r.unit in target:
                actions.append(UnitAction(r.unit, r.action, dict(r.args)))

        early, why = self.staging(intro, added, target, changed_keys)
        if after.collective:
            # Constructors can join a communicator. Only build hooks and local prepares run before Pause.
            early, why = [], {u: "the rank group has not reached its barrier" for u in added}
        for u, reason in sorted(why.items()):
            w.notes.append(f"{intro.proc}: {u} is added at the safe point: {reason}")
        specs = {s.id: s for s in after.units}
        stage = [specs[u] for u in early]
        add_at_safe_point = [specs[u] for u in added if u not in early]
        # keys new to this process: those of added units come with the units (participant), the others
        # (declared anew by a reloaded unit, or read from another role) are declared by the reload
        added_set = set(added)
        reload_plan: ReloadPlan | None = None
        if reload or removed or add_at_safe_point or self.changed:
            reload_plan = ReloadPlan(
                changed_modules=sorted(self.changed),
                units_to_reload=[specs[u] for u in sorted(reload)],
                units_to_add=add_at_safe_point, units_to_remove=sorted(removed),
                config={k: e for k, e in after.config.items() if k in new_keys and e.owner not in added_set},
            )
        config = {**changed_keys, **{k: v for k, v in new_keys.items()
                                      if after.config[k].owner in added_set and k in w.new.config}}
        return ProcActions(intro.proc, config=config, stage=stage, reload=reload_plan, actions=actions,
                           leads_epochs=leads_epochs, plan_after=after)
