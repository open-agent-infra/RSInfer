"""``core.plan``: the worker's execution plans (``plan@1``, stage2-contract.md §9), as SGLang's
``ModelRunner`` keeps its runners (srt/model_executor/runner/, e838360): an ``EagerRunner`` that
runs any step, and graph runners that replay the buckets they captured.

Bucket 0 prepares metadata and runs eagerly. The decode graph buckets are recorded when the unit
loads, at start or while the worker is paused, largest first into one memory pool; ``buckets``
lists them while what they were recorded over still holds. Nothing rebuilds them in place: a
change to what they were built from reloads this unit (``ctx.derived`` without a rebuild action),
after the units it was built from, and a rollback reloads the old one the same way.

``plan.cuda_graph``: ``off`` records nothing; ``auto`` records where it can and says why where it
cannot (no graph platform, a kernel that is not capturable, graphs that do not fit their memory);
``required`` fails the start in those cases, and has the executor refuse a decode step no graph
holds, before it changes any state.

At start the unit has every backend fix its kernel solutions per phase (``Backend.resolve``; the
selections are the plans' by-value dependencies) and logs one record of what runs on what, with
which state formats (§5.5.3, §8.1). A backend named in the config that cannot run here fails the
start.
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch

from core.contracts.kernels import CAPTURE
from core.contracts.plan import (
    GRAPH,
    Backend,
    BlockDrafter,
    CommitBackend,
    DevDraftBackend,
    DevSpecBackend,
    DevSpecPlanService,
    DraftChainBackend,
    PersistentBatch,
    Phase,
    Plan,
    PlanKey,
    PlanService,
    SpecPlugin,
)
from core.contracts.records import BatchPlan
from core.contracts.state import StateDecl
from core.contracts.tensor import Tensor
from platforms.base import StaleGraph
from core.plan.graph import (
    Dependencies,
    DraftChainGraphPlan,
    DraftExtendGraphPlan,
    DraftGraphPlan,
    GraphPlan,
    VerifyGraphPlan,
    buckets,
    eager_draft_padding_steps,
    eager_padding_step,
    eager_verify_padding_step,
    fetch_backends,
)
from unit.runtime.proxy import ServiceProxy, provision_of


def _accepts_kwarg(fn: Any, name: str) -> bool:
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _unwrap(obj: Any) -> Any:
    return provision_of(obj).target() if isinstance(obj, ServiceProxy) else obj


def phase_of(plan: BatchPlan) -> Phase:
    """A mixed step runs as an extend, as SGLang's ``EagerRunner`` runs MIXED as EXTEND."""
    return "decode" if plan.phase == "decode" else "prefill"


class EagerPlan:
    """``Plan`` for bucket 0: SGLang's ``EagerRunner``."""

    def __init__(self, model: Any, backends: Sequence[Backend]) -> None:
        self.model, self.backends = model, list(backends)
        self.fetchers = fetch_backends(self.backends)

    def run(self, batch: PersistentBatch, plan: BatchPlan, input_ids: Tensor, positions: Tensor,
            last_index: Tensor) -> Tensor:
        key = PlanKey(phase_of(plan), 0)
        for backend in self.backends:
            backend.prepare(batch, plan, key)
        for fetcher in self.fetchers:
            fetcher.fetch(input_ids, positions)
        return self.model.forward(input_ids, positions, last_index)


def resolution(platform: Any, states: Sequence[StateDecl],
               backends: Mapping[str, Mapping[str, Mapping[str, str]]]) -> dict[str, Any]:
    """The start-up record: the platform, each state kind's dtypes (and page size), and per phase
    each backend's choice, with the one of a decode step replayed from a graph; verify does not run
    in stage 2 yet."""
    kinds: dict[str, dict[str, Any]] = {}
    for d in states:
        kinds.setdefault(d.kind, {**{name: dtype for name, (_, dtype) in d.tensors.items()},
                                  **({"page_size": d.tokens_per_item} if d.tokens_per_item else {})})
    devices = platform.devices()
    return {"platform": platform.info().name, "device": list(devices[0].capabilities) if devices else [],
            "states": kinds, **{phase: {name: r[phase] for name, r in backends.items()}
                                for phase in ("prefill", "decode", GRAPH)}, "verify": "disabled"}


def _unique_backends(*groups: Sequence[Backend]) -> list[Backend]:
    seen: set[int] = set()
    out: list[Backend] = []
    for group in groups:
        for backend in group:
            key = id(backend)
            if key not in seen:
                seen.add(key)
                out.append(backend)
    return out


def _state_capacity_limits(states: Sequence[StateDecl]) -> dict[str, int]:
    by_kind: dict[str, list[StateDecl]] = {}
    for d in states:
        by_kind.setdefault(d.kind, []).append(d)
    limits: dict[str, int] = {}
    for kind, decls in by_kind.items():
        first = decls[0]
        if any((d.kind, d.lifetime, d.tokens_per_item) != (first.kind, first.lifetime, first.tokens_per_item)
               for d in decls):
            raise ValueError(f"layers sharing state kind {kind!r} must use the same item geometry")
        width = 1 if first.lifetime == "slot" else first.tokens_per_item
        if width <= 0:
            raise ValueError(f"state kind {kind!r} needs a positive item width")
        limit = (1 << 63) // width - 1
        if limit < 1:
            raise ValueError(f"state kind {kind!r} item width {width} exceeds the int64 slot limit")
        limits[kind] = limit
    return limits


class Plans:
    """``plan@1``."""

    def __init__(self, model: Any, backends: Sequence[Backend], required: bool = False, *,
                 draft_backends: Sequence[Backend] = (), commit_backends: Sequence[Backend] = (),
                 spec_plugin: SpecPlugin | None = None, block_drafter: BlockDrafter | None = None) -> None:
        self.eager = EagerPlan(model, backends)
        self.required = required
        self.draft_backends, self.commit_backends = list(draft_backends), list(commit_backends)
        """The backends a draft forward prepares, and those implementing ``CommitBackend`` that
        commit recurrent states after a speculative verify step."""
        self._commit_accepts_event = [_accepts_kwarg(getattr(_unwrap(b), "commit", None), "after_event")
                                      for b in self.commit_backends]
        self._draft_is_subset = all(b in self.eager.backends for b in self.draft_backends)
        self.spec_plugin = spec_plugin
        """Optional ``SpecPlugin`` exposed on ``model.spec_plugin``."""
        self.block_drafter = block_drafter
        """Optional ``BlockDrafter`` exposed on ``model.block_drafter``."""
        self.resolved: Mapping[str, Any] = {}
        """The start-up record (``resolution``, and what became of the graphs)."""
        self.idle_graph: Any = None
        self.graphs: dict[int, GraphPlan] = {}
        self.verify_graphs: dict[int, VerifyGraphPlan] = {}
        """With speculation, the verify steps' graphs instead of the decode steps' (doc/specs/mtp.md), each
        with the draft model's extend after it."""
        self.draft_graphs: dict[int, DraftGraphPlan] = {}
        """With speculation of more than two tokens, the draft model's decode forward."""
        self.draft_chain_graphs: dict[int, DraftChainGraphPlan] = {}
        """With ``plan.draft_chain_graph = true`` and ``DraftChainBackend`` support, all ``D - 2``
        draft decode forwards fused into one CUDA graph per bucket."""
        self.replayed: VerifyGraphPlan | None = None
        """The verify graph the step in progress replayed: its draft extend replays on its metadata."""
        self.replayed_greedy: bool = False
        """Whether the last replayed verify graph returned in-graph greedy token predictions."""
        self._prepared_prefill: tuple[PersistentBatch, BatchPlan] | None = None
        """Exact ``(batch, plan)`` prepared by ``prefill_hidden`` so an immediate ``draft`` reuses it."""
        self.deps: Dependencies | None = None
        """What every bucket was recorded over."""

    def replay_idle(self) -> bool:
        if self.idle_graph is None or self.deps is None or not self.deps.valid():
            return False
        prepare_idle = getattr(self.eager.model, "prepare_idle", None)
        if prepare_idle is not None:
            prepare_idle()
        self.idle_graph.replay()
        stepped = getattr(self.eager.model, "stepped", None)
        if stepped is not None:
            stepped()
        return True

    def buckets(self, phase: Phase) -> list[int]:
        """A step's one dependency check: the executor asks here before it changes any state."""
        if phase != "decode" or self.deps is None or not self.deps.valid():
            return []
        return list(self.graphs)

    def get(self, key: PlanKey) -> Plan:
        self._prepared_prefill = None
        if key.bucket == 0:
            return self.eager
        if key.phase == "decode" and key.bucket in self.graphs:
            return self.graphs[key.bucket]
        raise LookupError(f"no {key.phase} graph of bucket {key.bucket} is ready")

    # ------------------------------------------------------------ speculation (doc/specs/mtp.md)

    def prefill_hidden(self, batch: PersistentBatch, plan: BatchPlan, input_ids: Tensor, positions: Tensor,
                       last_index: Tensor) -> tuple[Tensor, Tensor]:
        self._prepared_prefill = None
        for backend in self.eager.backends:
            backend.prepare(batch, plan, PlanKey("prefill", 0))
        out = self.eager.model.forward_hidden(input_ids, positions, last_index)
        self._prepared_prefill = (batch, plan)
        return out

    @property
    def supports_greedy_verify(self) -> bool:
        return any(g.greedy_in_graph for g in self.verify_graphs.values())

    @property
    def has_replayed_extend(self) -> bool:
        return self.replayed is not None and self.replayed.extend is not None

    def _finish_verify_out(
        self, graph: VerifyGraphPlan, out: tuple[Tensor, Tensor], greedy: bool
    ) -> tuple[Tensor, Tensor]:
        if not graph.greedy_in_graph:
            self.replayed_greedy = False
            return out
        if greedy:
            self.replayed_greedy = True
            return out
        self.replayed_greedy = False
        assert graph.final_hidden is not None
        tokens = out[0].shape[0]
        with torch.inference_mode():
            return self.eager.model.logits_from_hidden(graph.final_hidden[:tokens]), out[1]

    def verify(self, batch: PersistentBatch, view: BatchPlan, input_ids: Tensor,
               positions: Tensor, *, sync_bucket: int = 0, greedy: bool = False) -> tuple[Tensor, Tensor]:
        self.replayed = None
        self.replayed_greedy = False
        self._prepared_prefill = None
        if sync_bucket >= 0:
            need = max(len(view.rows), sync_bucket)
            fits = [b for b in self.verify_graphs if b >= need]
            if fits and self.deps is not None and self.deps.valid():
                try:
                    graph = self.verify_graphs[min(fits)]
                    out = graph.run(batch, view, input_ids, positions)
                    self.replayed = graph
                    return self._finish_verify_out(graph, out, greedy)
                except StaleGraph:
                    if self.required:
                        raise
            elif self.required and self.verify_graphs:
                raise StaleGraph(f"no ready verify graph holds {need} rows, and graphs are required")
        for backend in self.eager.backends:
            backend.prepare(batch, view, PlanKey("decode", 0))
        every = torch.arange(input_ids.shape[0], device=input_ids.device)
        return self.eager.model.forward_hidden(input_ids, positions, every)

    def draft(self, batch: PersistentBatch, view: BatchPlan, input_ids: Tensor, positions: Tensor, hidden: Tensor,
              last_index: Tensor, *, sync_bucket: int = 0) -> tuple[Tensor, Tensor]:
        """The draft model's forward: replayed for a speculative step's decode forwards and its extend
        (a decode view with ``draft_tokens``, after ``verify``), eager for a prefill's extend."""
        prepared = self._prepared_prefill
        self._prepared_prefill = None
        if view.phase == "decode" and view.draft_tokens:
            graph, self.replayed = self.replayed, None
            if graph is not None and graph.extend is not None:
                return graph.extend.run(view, input_ids, last_index)
            if self.required and self.verify_graphs:
                raise StaleGraph("a draft extend after a verify step that was not replayed, and graphs are required")
        elif view.phase == "decode" and sync_bucket >= 0:
            need = max(len(view.rows), sync_bucket)
            fits = [b for b in self.draft_graphs if b >= need]
            if fits and self.deps is not None and self.deps.valid():
                return self.draft_graphs[min(fits)].run(batch, view, input_ids, positions, hidden)
            if self.required and (self.draft_graphs or self.draft_chain_graphs):
                raise StaleGraph(f"no ready draft graph holds {need} rows, and graphs are required")
        if not (self._draft_is_subset and view.phase != "decode" and prepared is not None
                and prepared[0] is batch and prepared[1] is view):
            for backend in self.draft_backends:
                backend.prepare(batch, view, PlanKey(phase_of(view), 0))
        return self.eager.model.draft_forward(input_ids, positions, hidden, last_index)

    def supports_dev_spec(self, n: int, steps: int, *, sync_bucket: int = 0) -> bool:
        """Whether a speculative decode step of ``n`` rows can run via device-resident graph replay."""
        if sync_bucket < 0 or n <= 0 or self.deps is None or not self.deps.valid():
            return False
        need = max(n, sync_bucket)
        v_fits = [b for b in self.verify_graphs if b >= need]
        if not v_fits:
            return False
        v_bucket = min(v_fits)
        d_bucket = 0
        if self.block_drafter is not None:
            if not self.block_drafter.supports_async_draft(need):
                return False
        else:
            if self.verify_graphs[v_bucket].extend is None:
                return False
            if steps > 2:
                use_chain = bool(self.draft_chain_graphs)
                d_source = self.draft_chain_graphs if use_chain else self.draft_graphs
                d_fits = [b for b in d_source if b >= need]
                if not d_fits:
                    return False
                d_bucket = min(d_fits)
                for backend in self.draft_backends:
                    target = _unwrap(backend)
                    if use_chain:
                        if not isinstance(target, DraftChainBackend):
                            return False
                    elif not isinstance(target, DevDraftBackend):
                        return False
                    if (backend not in self.eager.backends and isinstance(target, DevSpecBackend)
                            and not cast(DevSpecBackend, backend).can_prepare_spec_dev(v_bucket, steps, d_bucket)):
                        return False
        if not self.eager.backends:
            return False
        for backend in self.eager.backends:
            if not isinstance(_unwrap(backend), DevSpecBackend):
                return False
            if not cast(DevSpecBackend, backend).can_prepare_spec_dev(v_bucket, steps, d_bucket):
                return False
        return True

    def draft_chain_dev(self, batch: PersistentBatch, n: int, idx_dev: Tensor,
                        start_dev: Tensor, *, sync_bucket: int = 0) -> Tensor | None:
        if sync_bucket < 0:
            return None
        need = max(n, sync_bucket)
        fits = [b for b in self.draft_chain_graphs if b >= need]
        if not fits or self.deps is None or not self.deps.valid():
            return None
        try:
            return self.draft_chain_graphs[min(fits)].run_dev(batch, n, idx_dev, start_dev)
        except StaleGraph:
            if self.required:
                raise
            return None

    def draft_decode_dev(self, batch: PersistentBatch, n: int, idx_dev: Tensor, input_ids: Tensor,
                         positions: Tensor, hidden: Tensor, *, sync_bucket: int = 0) -> tuple[Tensor, Tensor] | None:
        if sync_bucket < 0:
            return None
        need = max(n, sync_bucket)
        fits = [b for b in self.draft_graphs if b >= need]
        if not fits or self.deps is None or not self.deps.valid():
            return None
        try:
            return self.draft_graphs[min(fits)].run_dev(batch, n, idx_dev, input_ids, positions, hidden)
        except StaleGraph:
            if self.required:
                raise
            return None

    def verify_dev(self, batch: PersistentBatch, rids: Sequence[int], idx_dev: Tensor, start_dev: Tensor,
                   start_lb: Sequence[int], input_ids: Tensor, positions: Tensor,
                   *, sync_bucket: int = 0, greedy: bool = False) -> tuple[Tensor, Tensor] | None:
        self.replayed = None
        self.replayed_greedy = False
        self._prepared_prefill = None
        if sync_bucket < 0:
            return None
        need = max(len(rids), sync_bucket)
        fits = [b for b in self.verify_graphs if b >= need]
        if not fits or self.deps is None or not self.deps.valid():
            return None
        graph = self.verify_graphs[min(fits)]
        try:
            out = graph.run_dev(batch, rids, idx_dev, start_dev, start_lb, input_ids, positions)
        except StaleGraph:
            if self.required:
                raise
            return None
        if out is not None:
            self.replayed = graph
            return self._finish_verify_out(graph, out, greedy)
        return out

    def draft_extend_fast(self, n: int, input_ids: Tensor, last_index: Tensor) -> tuple[Tensor, Tensor] | None:
        graph = self.replayed
        if graph is None or graph.extend is None:
            return None
        self.replayed = None
        try:
            return graph.extend.run_fast(n, input_ids, last_index)
        except StaleGraph:
            if self.required:
                raise
            return None

    def commit(self, steps: Tensor, track_steps: Tensor, *, after_event: Any = None) -> None:
        for backend, accepts_ev in zip(self.commit_backends, self._commit_accepts_event, strict=True):
            if accepts_ev:
                cast(Any, backend).commit(steps, track_steps, after_event=after_event)
            else:
                if after_event is not None and steps.device.type == "cuda":
                    after_event.wait(torch.cuda.current_stream())
                cast(CommitBackend, backend).commit(steps, track_steps)

    def close(self) -> None:
        """After the step stream and the consumers of the last logits are done. The graphs' pool
        goes back to the device: PyTorch would keep its blocks cached where the next graphs,
        recorded into a pool of their own, cannot use them."""
        had_cuda_graphs = bool(self.graphs or self.verify_graphs or self.draft_graphs
                               or self.draft_chain_graphs or self.idle_graph is not None)
        if not had_cuda_graphs and self.spec_plugin is None:
            return
        if had_cuda_graphs and torch.cuda.is_available():
            torch.cuda.synchronize()
        if self.idle_graph is not None:
            self.idle_graph.close()
            self.idle_graph = None
        for graph in [*self.graphs.values(), *self.verify_graphs.values(),
                      *self.draft_graphs.values(), *self.draft_chain_graphs.values()]:
            graph.close()
        if self.spec_plugin is not None:
            self.spec_plugin.close_graphs()
        self.graphs, self.verify_graphs, self.draft_graphs, self.draft_chain_graphs = {}, {}, {}, {}
        self.deps, self.replayed, self.replayed_greedy, self._prepared_prefill = None, None, False, None
        for backend in _unique_backends(self.eager.backends, self.draft_backends):
            backend.release_graphs()
        if had_cuda_graphs and torch.cuda.is_available():
            torch.cuda.empty_cache()


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        mode, budget = config["plan.cuda_graph"], config["plan.graph_memory_bytes"]
        self.draft_chain_graph = bool(config["plan.draft_chain_graph"])
        model = ctx.use("model@1")
        names = list(dict.fromkeys(model.assembly.layers))
        backends: list[Backend] = [model.backends[name] for name in names]
        self.model, self.backends = model, backends
        self.catalog = ctx.use("kernels.catalog@1")
        self.batch, self.weights = ctx.use("worker.batch@1"), ctx.use("state.weights@1")
        paged_kinds = list(dict.fromkeys(d.kind for d in model.assembly.states if d.lifetime == "request"))
        if len(paged_kinds) > 1:
            raise ValueError(f"worker.batch supports at most one paged (request-lifetime) state kind, got {paged_kinds}")
        raw_plugin = getattr(model, "spec_plugin", None)
        raw_drafter = getattr(model, "block_drafter", None)
        if raw_plugin is not None and raw_drafter is not None:
            raise ValueError("a model cannot expose both spec_plugin and block_drafter simultaneously")
        validated_plugin: SpecPlugin | None = None
        if raw_plugin is not None:
            target = _unwrap(raw_plugin)
            if not isinstance(target, SpecPlugin):
                raise TypeError(
                    f"model.spec_plugin ({type(target).__name__}) must implement core.contracts.plan.SpecPlugin"
                )
            validated_plugin = cast(SpecPlugin, raw_plugin)
        validated_drafter: BlockDrafter | None = None
        if raw_drafter is not None:
            target = _unwrap(raw_drafter)
            if not isinstance(target, BlockDrafter):
                raise TypeError(
                    f"model.block_drafter ({type(target).__name__}) must implement core.contracts.plan.BlockDrafter"
                )
            validated_drafter = cast(BlockDrafter, raw_drafter)
        steps = int(getattr(model, "draft_tokens", 0))
        if steps < 0:
            raise ValueError(f"model.draft_tokens={steps} must be >= 0")
        spec_plugin = validated_plugin if steps else None
        block_drafter = validated_drafter if steps else None
        if spec_plugin is not None:
            caps = spec_plugin.capabilities
            if caps.owns_draft_tokens and not caps.skip_standard_draft_graphs:
                raise ValueError(
                    "SpecPlugin with owns_draft_tokens=True must also set skip_standard_draft_graphs=True"
                )
        needs_spec_buffers = bool(steps and (spec_plugin is None or not spec_plugin.capabilities.owns_draft_tokens))
        spec_hidden = 0
        spec_dtype = ""
        if needs_spec_buffers:
            spec_hidden = int(model.hidden_size)
            spec_dtype = str(model.dtype)
            if spec_hidden < 1:
                raise ValueError(f"model.hidden_size={spec_hidden} must be >= 1")
        self.stores = {kind: store for kind, store in model.stores.items()
                       if any(d.kind == kind for d in model.assembly.states)}
        limits = _state_capacity_limits(model.assembly.states)
        batch_page_size = int(getattr(self.batch, "page_size", 0) or 0)
        if batch_page_size > 0:
            batch_paged_limit = (1 << 63) // batch_page_size - 1
            if batch_paged_limit < 1:
                raise ValueError(f"batch page_size={batch_page_size} exceeds the int64 slot limit")
            for kind in paged_kinds:
                limits[kind] = min(limits[kind], batch_paged_limit)
        validated_caps: dict[str, int] = {}
        for kind, store in self.stores.items():
            cap_fn = getattr(store, "capacity", None)
            if callable(cap_fn):
                cap = int(cast(Any, cap_fn()))
                limit = limits[kind]
                if cap < 0 or cap > limit:
                    raise ValueError(f"{kind} store capacity {cap} exceeds the int64 slot limit [0, {limit}]")
                validated_caps[kind] = cap
        commit_backends = [b for b in backends if isinstance(_unwrap(b), CommitBackend)]
        explicit_draft = getattr(model, "draft_backends", None)
        if explicit_draft is not None:
            draft_backends = [model.backends[item] if isinstance(item, str) else item for item in explicit_draft]
        else:
            draft_backends = [b for b in backends if not isinstance(_unwrap(b), CommitBackend)]
        if needs_spec_buffers:
            # Record graph dependencies after all batch buffers exist; the executor's
            # initialization must not invalidate the verify graphs just captured here.
            self.batch.prepare_spec(steps, spec_hidden, spec_dtype)
        set_paged = getattr(self.batch, "set_paged_kinds", None)
        if callable(set_paged):
            set_paged(paged_kinds)
        else:
            register_paged = getattr(self.batch, "register_paged", None)
            if callable(register_paged):
                for kind in paged_kinds:
                    register_paged(kind)
        ensure_cap = getattr(self.batch, "ensure_capacity", None)
        if callable(ensure_cap):
            for kind, cap in validated_caps.items():
                ensure_cap(kind, cap)
        self.plans = Plans(model, backends, required=mode == "required",
                           draft_backends=draft_backends, commit_backends=commit_backends,
                           spec_plugin=spec_plugin, block_drafter=block_drafter)
        ctx.effect(lambda: self.plans.close, label="decode graphs")
        resolved = resolution(ctx.platform, model.assembly.states,
                              {name: b.resolve(model.assembly.states) for name, b in zip(names, backends, strict=True)})
        uncapturable = sorted({definition for chosen in resolved[GRAPH].values()
                               for definition, solution in chosen.items() if not solution})
        captured = [solution.removesuffix(" (fallback)") for chosen in resolved[GRAPH].values()
                    for definition, solution in chosen.items() if definition != "backend" and solution]
        sizes = buckets(mode, config["plan.graph_buckets"], config["batch.max_rows"], budget,
                        fixed_extent=any(CAPTURE in self.catalog.describe(s).requires for s in captured))
        reason = ("disabled" if mode == "off" else
                  "asleep (holder.sleep)" if config["holder.sleep"] else
                  "platform has no CUDA graph support" if "cuda_graph" not in resolved["device"] else
                  f"uncapturable decode kernels: {uncapturable}" if uncapturable else "")
        build: dict[str, Any] = {}
        if not reason:
            try:
                reason, build = self.record(sizes, budget, ctx.platform.graph())
            except (MemoryError, torch.OutOfMemoryError) as e:
                if self.plans.required:
                    raise
                reason = "the graphs do not fit: " + ". ".join(str(e).split(". ")[:2])
        if reason and self.plans.required and not config["holder.sleep"]:  # asleep, nothing runs
            raise ValueError(f"plan.cuda_graph=required: {reason}")
        # No rebuild action: core.deps reloads this unit when one of these changes, or when a unit
        # that registers kernels is added. Also without graphs: a kernel unit may bring them.
        ctx.derived("decode_graphs", rebuild="",
                    units=[*self.catalog.sources(), str(provision_of(self.catalog).owner.unit)])
        resolved["cuda_graph"] = {"mode": mode, "buckets": list(self.plans.graphs or self.plans.verify_graphs),
                                  **({"verify": True} if self.plans.verify_graphs else {}),
                                  **({"greedy_verify": True} if self.plans.supports_greedy_verify else {}),
                                  **({"block_drafter": True} if self.plans.block_drafter is not None else {}),
                                  **({"draft": True} if self.plans.draft_graphs else {}),
                                  **({"draft_chain": True} if self.plans.draft_chain_graphs else {}),
                                  "reason": reason, **build}
        self.plans.resolved = resolved
        print(f"core.plan: {json.dumps(resolved, sort_keys=True)}", file=sys.stderr, flush=True)
        ctx.provide("plan@1", self.plans)

    def record(self, sizes: Sequence[int], budget: int, recorder: Any) -> tuple[str, dict[str, Any]]:
        """Record a graph per bucket, or say why none is recorded. All or none: a failure frees
        what it recorded, and so does a set that keeps more device memory than ``budget``."""
        states = self.model.assembly.states
        self.batch.prepare(list(self.stores))
        device = self.batch.binding.buffers()["last_token"].device
        stores = list(self.stores.values())
        # An eager step of the padding row first. It shows what the forward runs besides the
        # backends' kernels (norms, linears, ...): eager's choices, which a captured step shares, so
        # they have to be capturable too. And the kernel libraries allocate in it what all their
        # steps share, eager ones included: that is not the graphs', stays when they are closed,
        # and is there before their memory is counted, on a cold start as after a reload.
        steps = int(getattr(self.model, "draft_tokens", 0))  # speculation: verify steps are replayed instead
        plugin = self.plans.spec_plugin
        drafter = self.plans.block_drafter
        skip_std_draft = drafter is not None or (plugin is not None and plugin.capabilities.skip_standard_draft_graphs)
        draft_backends = self.plans.draft_backends
        buffers = self.batch.binding.buffers()
        hidden = buffers["spec.hidden"][:1] if steps and "spec.hidden" in buffers else None
        with recorder.warmup(), self.catalog.recording() as used:
            if steps:
                eager_verify_padding_step(self.batch, self.model, self.backends, stores, device, steps)
                if not skip_std_draft:
                    assert hidden is not None
                    eager_draft_padding_steps(self.batch, self.model, draft_backends, stores, device, steps,
                                              hidden.clone())
            else:
                eager_padding_step(self.batch, self.model, self.backends, stores, device)
        uncapturable = sorted(s for s in used if not self.catalog.describe(s).capturable)
        if uncapturable:
            return f"uncapturable decode kernels: {uncapturable}", {}
        graphs: dict[int, Any] = {size: VerifyGraphPlan(size, steps, device, self.backends) if steps
                                  else GraphPlan(size, device, self.backends) for size in sorted(sizes, reverse=True)}
        use_chain = (
            not skip_std_draft
            and self.draft_chain_graph
            and steps > 2 and hidden is not None and bool(draft_backends)
            and all(isinstance(_unwrap(b), DraftChainBackend)
                    and cast(DraftChainBackend, b).supports_draft_chain_dev(device) for b in draft_backends)
        )
        draft_chains: dict[int, DraftChainGraphPlan] = (
            {size: DraftChainGraphPlan(size, steps, device, draft_backends) for size in graphs}
            if use_chain else {}
        )
        drafts: dict[int, DraftGraphPlan] = (
            {size: DraftGraphPlan(size, self.model.hidden_size, hidden.dtype, device, draft_backends)
             for size in graphs}
            if steps > 2 and hidden is not None and not skip_std_draft and not use_chain else {}
        )
        seconds: dict[str, float] = {}
        before = 0
        try:
            if 1 not in graphs:
                # Only a graph of one lane can be held to the eager logits (GraphPlan.capture):
                # with no such bucket, record one for the check alone, and have the backends
                # drop what they keep for it (they hold no other bucket yet).
                probe: Any = VerifyGraphPlan(1, steps, device, self.backends) if steps else GraphPlan(1, device, self.backends)
                try:
                    probe.capture(self.batch, self.model, stores, recorder)
                finally:
                    probe.close()
                    for backend in self.backends:
                        backend.release_graphs()
            if plugin is not None and steps:
                plugin.prepare_graphs(list(graphs), steps, device, self.batch, self.backends, graphs, self.catalog)
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()  # count what the graphs keep, not what a cached block happened to hold
            before = torch.cuda.memory_reserved(device)
            # The largest first, into one pool: the smaller ones fit in what it took.
            for size, graph in graphs.items():
                started = time.perf_counter()
                graph.capture(self.batch, self.model, stores, recorder)
                if steps and not skip_std_draft:  # its draft extend runs on its metadata and its output: right after it
                    graph.extend = DraftExtendGraphPlan(graph, draft_backends)
                    graph.extend.capture(self.batch, self.model, stores, recorder)
                if size in draft_chains:
                    draft_chains[size].capture(self.batch, self.model, stores, recorder)
                if size in drafts:
                    drafts[size].capture(self.batch, self.model, stores, recorder)
                if plugin is not None and steps:
                    plugin.capture_bucket(size, self.batch, self.model, stores, recorder)
                seconds[str(size)] = round(time.perf_counter() - started, 3)
            capture_idle = getattr(self.model, "capture_idle", None)
            if not steps and capture_idle is not None:
                self.plans.idle_graph = capture_idle(recorder)
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            kept = torch.cuda.memory_reserved(device) - before
            if kept > budget:
                raise MemoryError(f"the decode graphs keep {kept} bytes of device memory, more than "
                                  f"plan.graph_memory_bytes = {budget}")
        except BaseException:
            torch.cuda.synchronize(device)
            if self.plans.idle_graph is not None:
                self.plans.idle_graph.close()
                self.plans.idle_graph = None
            for graph in [*graphs.values(), *drafts.values(), *draft_chains.values()]:
                graph.close()
            if plugin is not None and steps:
                plugin.close_graphs()
            for backend in _unique_backends(self.backends, draft_backends):
                backend.release_graphs()
            torch.cuda.empty_cache()
            raise
        # One generation per provider: a store counts its own over all its layers.
        all_backends = _unique_backends(self.backends, draft_backends)
        layer = {kind: next(d.layer for d in states if d.kind == kind) for kind in self.stores}
        self.plans.deps = Dependencies(
            [self.model, self.batch, self.weights, self.catalog, *all_backends, *stores],
            [lambda: self.batch.binding, lambda: self.weights.bind(""),
             *(lambda b=b: b.binding for b in all_backends),
             *(lambda kind=kind: self.stores[kind].bind(layer[kind]) for kind in self.stores)], self.catalog)
        if steps:
            self.plans.verify_graphs = dict(sorted(graphs.items()))
            self.plans.draft_graphs = dict(sorted(drafts.items()))
            self.plans.draft_chain_graphs = dict(sorted(draft_chains.items()))
        else:
            self.plans.graphs = dict(sorted(graphs.items()))
        plugin_summary = dict(plugin.graph_summary()) if plugin is not None and steps else {}
        return "", {"seconds": seconds, "kept_bytes": kept, "idle_graph": self.plans.idle_graph is not None,
                    **plugin_summary}


if TYPE_CHECKING:
    _: type[PlanService] = Plans
    __: type[DevSpecPlanService] = Plans
    ___: type[Plan] = EagerPlan
