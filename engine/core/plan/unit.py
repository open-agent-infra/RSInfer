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

import json
import sys
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch

from core.contracts.kernels import CAPTURE
from core.contracts.plan import (GRAPH, Backend, CommitBackend, DevSpecBackend, DraftChainBackend,
                                 PersistentBatch, Phase, Plan, PlanKey, PlanService)
from core.contracts.records import BatchPlan
from core.contracts.state import StateDecl
from core.contracts.tensor import Tensor
from platforms.base import StaleGraph
from core.plan.graph import (Dependencies, DraftChainGraphPlan, DraftExtendGraphPlan, DraftGraphPlan, GraphPlan,
                             VerifyGraphPlan, buckets, eager_draft_padding_steps, eager_padding_step,
                             eager_verify_padding_step, fetch)
from unit.runtime.proxy import ServiceProxy, provision_of


def _unwrap(obj: Any) -> Any:
    """Inspect the live target behind a ``ServiceProxy`` for Protocol checks without bypassing the proxy on calls."""
    return provision_of(obj).target() if isinstance(obj, ServiceProxy) else obj


def phase_of(plan: BatchPlan) -> Phase:
    """A mixed step runs as an extend, as SGLang's ``EagerRunner`` runs MIXED as EXTEND."""
    return "decode" if plan.phase == "decode" else "prefill"


class EagerPlan:
    """``Plan`` for bucket 0: SGLang's ``EagerRunner``."""

    def __init__(self, model: Any, backends: Sequence[Backend]) -> None:
        self.model, self.backends = model, list(backends)

    def run(self, batch: PersistentBatch, plan: BatchPlan, input_ids: Tensor, positions: Tensor,
            last_index: Tensor) -> Tensor:
        key = PlanKey(phase_of(plan), 0)
        for backend in self.backends:
            backend.prepare(batch, plan, key)
        fetch(self.backends, input_ids, positions)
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


class Plans:
    """``plan@1``."""

    def __init__(self, model: Any, backends: Sequence[Backend], required: bool = False, *,
                 attention: Sequence[Backend] = (), gdn: Sequence[Backend] = ()) -> None:
        self.eager = EagerPlan(model, backends)
        self.required = required
        self.attention, self.gdn = list(attention), list(gdn)
        """The backends a draft forward prepares (the draft model has attention layers only), and those
        that commit a verify step's GDN states."""
        self._gdn_commit_after_event: list[bool] = [self._backend_accepts_after_event(b) for b in self.gdn]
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
        """With speculation of more than two tokens and in-graph draft chain support, all D - 2
        draft decode forwards fused into one CUDA graph per bucket."""
        self.replayed: VerifyGraphPlan | None = None
        """The verify graph the step in progress replayed: its draft extend replays on its metadata."""
        self._prepared_prefill: tuple[PersistentBatch, BatchPlan] | None = None
        """Exact ``(batch, plan)`` prepared by ``prefill_hidden`` so the immediately following ``draft`` reuses it."""
        self.deps: Dependencies | None = None
        """What every bucket was recorded over."""

    def replay_idle(self, batch: PersistentBatch | None = None, bucket: int = 0) -> bool:
        self._prepared_prefill = None
        if bucket > 0 and batch is not None and self.deps is not None and self.deps.valid():
            if self.verify_graphs:
                fits = [b for b in self.verify_graphs if b >= bucket]
                if fits:
                    v_graph = self.verify_graphs[min(fits)]
                    if v_graph.steps > 2:
                        if v_graph.size in self.draft_chain_graphs:
                            self.draft_chain_graphs[v_graph.size].run_padding(batch)
                        elif v_graph.size in self.draft_graphs:
                            d_graph = self.draft_graphs[v_graph.size]
                            for _ in range(v_graph.steps - 2):
                                d_graph.run_padding(batch)
                    v_graph.run_padding(batch)
                    if v_graph.extend is not None:
                        v_graph.extend.run_padding()
                    stepped = getattr(self.eager.model, "stepped", None)
                    if stepped is not None:
                        stepped()
                    return True
            elif self.graphs:
                fits = [b for b in self.graphs if b >= bucket]
                if fits:
                    self.graphs[min(fits)].run_padding(batch)
                    stepped = getattr(self.eager.model, "stepped", None)
                    if stepped is not None:
                        stepped()
                    return True
        if self.idle_graph is None or self.deps is None or not self.deps.valid():
            return False
        self.eager.model.prepare_idle()
        self.idle_graph.replay()
        self.eager.model.stepped()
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

    def verify(self, batch: PersistentBatch, view: BatchPlan, input_ids: Tensor,
               positions: Tensor, *, sync_bucket: int = 0) -> tuple[Tensor, Tensor]:
        self.replayed = None
        self._prepared_prefill = None
        if sync_bucket >= 0:
            need = max(len(view.rows), sync_bucket)
            fits = [b for b in self.verify_graphs if b >= need]
            if fits and self.deps is not None and self.deps.valid():
                try:
                    graph = self.verify_graphs[min(fits)]
                    out = graph.run(batch, view, input_ids, positions)
                    self.replayed = graph
                    return out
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
        # ``self.attention`` is a subset of ``self.eager.backends``: when ``prefill_hidden`` just
        # prepared the exact same ``(batch, view)`` for ``PlanKey("prefill", 0)``, reuse its layout
        # instead of rebuilding every prefill metadata tensor a second time.
        if not (prepared is not None and prepared[0] is batch and prepared[1] is view and phase_of(view) == "prefill"):
            for backend in self.attention:
                backend.prepare(batch, view, PlanKey(phase_of(view), 0))
        return self.eager.model.draft_forward(input_ids, positions, hidden, last_index)

    def supports_dev_spec(self, n: int, steps: int, *, sync_bucket: int = 0) -> bool:
        """Whether ``n`` rows can replay Draft/Verify/DraftExtend CUDA graphs from device-resident starts."""
        if n <= 0 or sync_bucket < 0 or self.deps is None or not self.deps.valid():
            return False
        need = max(n, sync_bucket)
        v_fits = [b for b in self.verify_graphs if b >= need]
        if not v_fits:
            return False
        v_bucket = min(v_fits)
        if self.verify_graphs[v_bucket].extend is None:
            return False
        d_bucket = 0
        if steps > 2:
            d_source = self.draft_chain_graphs if self.draft_chain_graphs else self.draft_graphs
            d_fits = [b for b in d_source if b >= need]
            if not d_fits:
                return False
            d_bucket = min(d_fits)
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
        self._prepared_prefill = None
        if sync_bucket < 0:
            return None
        need = max(n, sync_bucket)
        fits = [b for b in self.draft_chain_graphs if b >= need]
        if not fits or self.deps is None or not self.deps.valid():
            return None
        graph = self.draft_chain_graphs[min(fits)]
        run_dev = getattr(graph, "run_dev", None)
        if run_dev is None:
            return None
        return run_dev(batch, n, idx_dev, start_dev)

    def draft_steps_dev(
        self,
        batch: PersistentBatch,
        n: int,
        steps: int,
        idx_dev: Tensor,
        start_dev: Tensor,
        drafts_out: Tensor,
        argmax_fn: Any,
        ext: Any,
        *,
        sync_bucket: int = 0,
    ) -> Tensor | None:
        self._prepared_prefill = None
        if sync_bucket < 0:
            return None
        need = max(n, sync_bucket)
        fits = [b for b in self.draft_graphs if b >= need]
        if not fits or self.deps is None or not self.deps.valid():
            return None
        graph = self.draft_graphs[min(fits)]
        run_steps = getattr(graph, "run_steps_dev", None)
        if run_steps is None:
            return None
        return run_steps(batch, n, steps, idx_dev, start_dev, drafts_out, argmax_fn, ext)

    def draft_decode_dev(self, batch: PersistentBatch, n: int, idx_dev: Tensor, input_ids: Tensor,
                         positions: Tensor, hidden: Tensor, *, sync_bucket: int = 0) -> tuple[Tensor, Tensor] | None:
        self._prepared_prefill = None
        if sync_bucket < 0:
            return None
        need = max(n, sync_bucket)
        fits = [b for b in self.draft_graphs if b >= need]
        if not fits or self.deps is None or not self.deps.valid():
            return None
        graph = self.draft_graphs[min(fits)]
        run_dev = getattr(graph, "run_dev", None)
        if run_dev is None:
            return None
        return run_dev(batch, n, idx_dev, input_ids, positions, hidden)

    def verify_dev(self, batch: PersistentBatch, rids: Sequence[int], idx_dev: Tensor, start_dev: Tensor,
                   start_lb: Sequence[int], input_ids: Tensor, positions: Tensor,
                   *, sync_bucket: int = 0) -> tuple[Tensor, Tensor] | None:
        self.replayed = None
        self._prepared_prefill = None
        if sync_bucket < 0:
            return None
        need = max(len(rids), sync_bucket)
        fits = [b for b in self.verify_graphs if b >= need]
        if not fits or self.deps is None or not self.deps.valid():
            return None
        graph = self.verify_graphs[min(fits)]
        run_dev = getattr(graph, "run_dev", None)
        if run_dev is None:
            return None
        out = run_dev(batch, rids, idx_dev, start_dev, start_lb, input_ids, positions)
        if out is not None:
            self.replayed = graph
        return out

    def draft_extend_fast(self, n: int, input_ids: Tensor, last_index: Tensor) -> tuple[Tensor, Tensor] | None:
        graph = self.replayed
        if graph is None or graph.extend is None:
            return None
        run_fast = getattr(graph.extend, "run_fast", None)
        if run_fast is None:
            return None
        self.replayed = None
        return run_fast(n, input_ids, last_index)

    @staticmethod
    def _backend_accepts_after_event(backend: Any) -> bool:
        import inspect
        fn = getattr(_unwrap(backend), "commit", None)
        if fn is None:
            return False
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return "after_event" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def commit(self, steps: Tensor, track_steps: Tensor, after_event: Any = None) -> None:
        for backend, accepts_event in zip(self.gdn, self._gdn_commit_after_event, strict=True):
            if after_event is None:
                cast(CommitBackend, backend).commit(steps, track_steps)
            elif accepts_event:
                cast(CommitBackend, backend).commit(steps, track_steps, after_event=after_event)
            else:
                if hasattr(after_event, "wait"):
                    after_event.wait(torch.cuda.current_stream())
                cast(CommitBackend, backend).commit(steps, track_steps)

    def close(self) -> None:
        """After the step stream and the consumers of the last logits are done. The graphs' pool
        goes back to the device: PyTorch would keep its blocks cached where the next graphs,
        recorded into a pool of their own, cannot use them."""
        if (not self.graphs and not self.verify_graphs and not self.draft_graphs
                and not self.draft_chain_graphs and self.idle_graph is None):
            return
        torch.cuda.synchronize()
        if self.idle_graph is not None:
            self.idle_graph.close()
            self.idle_graph = None
        for graph in [*self.graphs.values(), *self.verify_graphs.values(),
                      *self.draft_graphs.values(), *self.draft_chain_graphs.values()]:
            graph.close()
        self.graphs, self.verify_graphs, self.draft_graphs, self.draft_chain_graphs = {}, {}, {}, {}
        self.deps, self.replayed, self._prepared_prefill = None, None, None
        for backend in self.eager.backends:
            backend.release_graphs()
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
        if steps := int(getattr(model, "draft_tokens", 0)):
            # Record graph dependencies after all batch buffers exist; the executor's
            # initialization must not invalidate the verify graphs just captured here.
            self.batch.prepare_spec(steps, model.hidden_size, model.dtype)
        self.stores = {kind: store for kind, store in model.stores.items()
                       if any(d.kind == kind for d in model.assembly.states)}
        self.plans = Plans(
            model, backends, required=mode == "required",
            attention=[b for n, b in zip(names, backends, strict=True)
                       if n == "layers.attn@1" or getattr(b, "handles_draft", False)],
            gdn=[b for b in backends if isinstance(_unwrap(b), CommitBackend)],
        )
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
        buckets_recorded = list(self.plans.graphs or self.plans.verify_graphs)
        cuda_graph_active = bool(buckets_recorded)
        mem_snapshot: dict[str, float] = {}
        try:
            dev = self.batch.binding.buffers()["last_token"].device
            if getattr(dev, "type", "") == "cuda" and torch.cuda.is_available():
                gib = float(1 << 30)
                mem_snapshot = {
                    "gpu_allocated_gb": round(torch.cuda.memory_allocated(dev) / gib, 3),
                    "gpu_reserved_gb": round(torch.cuda.memory_reserved(dev) / gib, 3),
                    "gpu_total_gb": round(torch.cuda.get_device_properties(dev).total_memory / gib, 3),
                }
        except Exception:
            pass
        kept_bytes = int(build.get("kept_bytes", 0)) if isinstance(build.get("kept_bytes"), (int, float)) else 0
        resolved["cuda_graph"] = {"active": cuda_graph_active, "mode": mode, "buckets": buckets_recorded,
                                  "budget_bytes": budget,
                                  **({"verify": True} if self.plans.verify_graphs else {}),
                                  **({"draft": True} if (self.plans.draft_graphs or self.plans.draft_chain_graphs) else {}),
                                  **({"draft_chain": True} if self.plans.draft_chain_graphs else {}),
                                  "reason": reason, **build}
        if mem_snapshot:
            resolved["memory"] = mem_snapshot
        self.plans.resolved = resolved
        print(f"core.plan: {json.dumps(resolved, sort_keys=True)}", file=sys.stderr, flush=True)
        gib = float(1 << 30)
        if mode == "auto" and reason and not config["holder.sleep"]:
            print(
                f"core.plan[summary]: ERROR cuda_graph=False (fallback to EAGER!) mode={mode} "
                f"budget_gb={budget / gib:.2f} reason={reason}",
                file=sys.stderr,
                flush=True,
            )
        else:
            mem_str = (
                f" gpu_alloc_gb={mem_snapshot['gpu_allocated_gb']:.2f}/{mem_snapshot['gpu_total_gb']:.2f}"
                if mem_snapshot else ""
            )
            print(
                f"core.plan[summary]: cuda_graph={cuda_graph_active} mode={mode} buckets={buckets_recorded} "
                f"kept_gb={kept_bytes / gib:.2f}/{budget / gib:.2f}{mem_str} "
                f"verify={bool(self.plans.verify_graphs)} draft_chain={bool(self.plans.draft_chain_graphs)}",
                file=sys.stderr,
                flush=True,
            )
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
        attention = self.plans.attention
        hidden = self.batch.binding.buffers()["spec.hidden"][:1] if steps else None
        with recorder.warmup(), self.catalog.recording() as used:
            if steps:
                assert hidden is not None
                eager_verify_padding_step(self.batch, self.model, self.backends, stores, device, steps)
                eager_draft_padding_steps(self.batch, self.model, attention, stores, device, steps, hidden.clone())
            else:
                eager_padding_step(self.batch, self.model, self.backends, stores, device)
        uncapturable = sorted(s for s in used if not self.catalog.describe(s).capturable)
        if uncapturable:
            return f"uncapturable decode kernels: {uncapturable}", {}
        graphs: dict[int, Any] = {size: VerifyGraphPlan(size, steps, device, self.backends) if steps
                                  else GraphPlan(size, device, self.backends) for size in sorted(sizes, reverse=True)}
        use_chain = (
            self.draft_chain_graph
            and steps > 2 and hidden is not None and bool(attention)
            and all(isinstance(_unwrap(b), DraftChainBackend)
                    and cast(DraftChainBackend, b).supports_draft_chain_dev(device) for b in attention)
        )
        draft_chains: dict[int, DraftChainGraphPlan] = (
            {size: DraftChainGraphPlan(size, steps, device, attention, catalog=self.catalog) for size in graphs}
            if use_chain else {}
        )
        drafts: dict[int, DraftGraphPlan] = (
            {size: DraftGraphPlan(size, self.model.hidden_size, hidden.dtype, device, attention)
             for size in graphs}
            if steps > 2 and hidden is not None and not use_chain else {}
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
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()  # count what the graphs keep, not what a cached block happened to hold
            before = torch.cuda.memory_reserved(device)
            # The largest first, into one pool: the smaller ones fit in what it took.
            for size, graph in graphs.items():
                started = time.perf_counter()
                graph.capture(self.batch, self.model, stores, recorder)
                if steps:  # its draft extend runs on its metadata and its output: right after it
                    graph.extend = DraftExtendGraphPlan(graph, attention)
                    graph.extend.capture(self.batch, self.model, stores, recorder)
                if size in draft_chains:
                    draft_chains[size].capture(self.batch, self.model, stores, recorder)
                elif size in drafts:
                    drafts[size].capture(self.batch, self.model, stores, recorder)
                seconds[str(size)] = round(time.perf_counter() - started, 3)
            capture_idle = getattr(self.model, "capture_idle", None)
            if not steps and capture_idle is not None:
                self.plans.idle_graph = capture_idle(recorder)
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            kept = torch.cuda.memory_reserved(device) - before
            max_kept = kept
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                reduce_dev = device if dist.get_backend() == "nccl" else torch.device("cpu")
                t_kept = torch.tensor([kept], dtype=torch.int64, device=reduce_dev)
                dist.all_reduce(t_kept, op=dist.ReduceOp.MAX)
                max_kept = int(t_kept.item())
            if max_kept > budget:
                raise MemoryError(
                    f"the decode graphs keep {kept} bytes on this rank (max {max_kept} bytes across ranks), "
                    f"more than plan.graph_memory_bytes = {budget}"
                )
        except BaseException:
            torch.cuda.synchronize(device)
            if self.plans.idle_graph is not None:
                self.plans.idle_graph.close()
                self.plans.idle_graph = None
            for graph in [*graphs.values(), *drafts.values(), *draft_chains.values()]:
                graph.close()
            for backend in self.backends:
                backend.release_graphs()
            torch.cuda.empty_cache()
            raise
        # One generation per provider: a store counts its own over all its layers.
        layer = {kind: next(d.layer for d in states if d.kind == kind) for kind in self.stores}
        self.plans.deps = Dependencies(
            [self.model, self.batch, self.weights, self.catalog, *self.backends, *stores],
            [lambda: self.batch.binding, lambda: self.weights.bind(""),
             *(lambda b=b: b.binding for b in self.backends),
             *(lambda kind=kind: self.stores[kind].bind(layer[kind]) for kind in self.stores)], self.catalog)
        if steps:
            self.plans.verify_graphs = dict(sorted(graphs.items()))
            self.plans.draft_graphs = dict(sorted(drafts.items()))
            self.plans.draft_chain_graphs = dict(sorted(draft_chains.items()))
        else:
            self.plans.graphs = dict(sorted(graphs.items()))
        return "", {"seconds": seconds, "kept_bytes": kept, "idle_experts": self.plans.idle_graph is not None}


if TYPE_CHECKING:
    _: type[PlanService] = Plans
    __: type[Plan] = EagerPlan
