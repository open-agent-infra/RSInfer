"""The plan unit, the backends it records graphs over, and the worker's persistent batch
(stage2-contract.md §8, §9). The CUDA graph rules here come from the GPU probes (#17).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import msgspec

from core.contracts.records import BatchPlan, RowDelta, StateOps
from core.contracts.sampling import SamplingParams
from core.contracts.state import StateDecl
from core.contracts.tensor import Binding, Tensor

type Phase = Literal["prefill", "decode"]

GRAPH = "graph"
"""Beside the phases, in what ``Backend.resolve`` returns: a decode step replayed from a graph. It
calls the decode definitions with the solutions the kernel catalog picks for a captured step
(``Catalog.select(capture=True)``), which may differ from an eager decode step's."""


class PlanKey(msgspec.Struct, frozen=True):
    phase: Phase
    """``prefill`` also for a mixed step, which runs as an extend (§8.7)."""
    bucket: int
    """A graph's captured capacity, in rows for a decode graph; 0 = eager. Prefill and mixed steps
    are eager in v0 (§9.1)."""


class Plan(Protocol):
    """One way to run the model forward for a step (stage2-contract.md §9.1): embedding, every
    layer with its state updates, the final norm and the LM head; sampling is outside. The eager
    plan and the graph plans of ``plan@1`` take the same call, as SGLang's ``EagerRunner`` and
    ``DecodeCudaGraphRunner`` do under one ``ModelRunner``."""

    def run(self, batch: PersistentBatch, plan: BatchPlan, input_ids: Tensor, positions: Tensor,
            last_index: Tensor) -> Tensor:
        """Every backend prepares for this plan's key, then the model runs eagerly or the graph
        replays; a graph copies the inputs into its fixed buffers and pads the rows to its bucket
        itself. ``input_ids`` and ``positions`` ``[tokens]`` are the step's tokens in row order,
        ``last_index`` ``[rows]`` each row's last one. Returns the logits ``[rows, vocab]`` of the
        real rows, valid until the next run of any plan of the service; the work may still be
        running on the step stream. A graph that was closed raises ``platforms.base.StaleGraph``;
        one whose dependencies changed is no longer among ``PlanService.buckets`` (§9.3)."""
        ...


class PlanService(Protocol):
    """``plan@1`` in every worker: the eager plan and the graph plans of the current configuration.
    The only unit that may record graphs (``captures_graph``). The worker picks the plan of each
    step itself, before it changes any state (§9.1)."""

    @property
    def required(self) -> bool:
        """Decode steps must replay a graph (``plan.cuda_graph = required``): the worker refuses a
        decode step no listed bucket holds, before it changes any state, instead of running it
        eagerly."""
        ...

    def replay_idle(self) -> bool:
        """Participate in this step's multi-rank collectives on a rank with no requests, if a valid
        idle graph exists."""
        ...

    def buckets(self, phase: Phase) -> list[int]:
        """The graph buckets that are ready and whose dependencies hold, from the bucketing policy
        (powers of 2 by default). The eager plan, bucket 0, is always there and not listed. This is
        the dependency check of a step: the worker asks once, before it changes any state, and runs
        the plan it then gets."""
        ...

    def get(self, key: PlanKey) -> Plan:
        """The plan for ``key``; ``LookupError`` if no such plan is ready."""
        ...

    # Speculation (doc/specs/mtp.md): the forwards of a speculative step, eager. ``view`` is the
    # step as the backends see it: a verify view is a decode plan with ``draft_tokens`` D and D
    # tokens per row from where each row is; a draft view is a decode or prefill plan of the draft
    # model's tokens, with ``draft_tokens`` 0.

    def prefill_hidden(self, batch: PersistentBatch, plan: BatchPlan, input_ids: Tensor, positions: Tensor,
                       last_index: Tensor) -> tuple[Tensor, Tensor]:
        """``run`` for a prefill step that also returns every token's hidden state."""
        ...

    def verify(self, batch: PersistentBatch, view: BatchPlan, input_ids: Tensor,
               positions: Tensor, *, sync_bucket: int = 0, greedy: bool = False) -> tuple[Tensor, Tensor]:
        """The target model over each row's D tokens: logits (or greedy token predictions when
        ``greedy=True`` and the captured graph implements ``GreedyVerifyModel``) and hidden states
        ``[rows * D, ...]``. Recurrent state backends implementing ``CommitBackend`` keep
        intermediate states per step until ``commit`` writes the accepted step's state.

        ``sync_bucket`` controls graph bucket selection across tensor-parallel ranks: ``0`` picks
        the smallest local bucket >= ``len(view.rows)``, ``> 0`` enforces a minimum bucket floor
        synchronized across ranks, and ``< 0`` forces eager execution (bypassing ``required``)."""
        ...

    def draft(self, batch: PersistentBatch, view: BatchPlan, input_ids: Tensor, positions: Tensor, hidden: Tensor,
              last_index: Tensor, *, sync_bucket: int = 0) -> tuple[Tensor, Tensor]:
        """The draft model (``DraftModel.draft_forward``) after its draft backends prepared ``view``.
        ``sync_bucket`` follows the same ``0`` / ``> 0`` / ``< 0`` semantics as ``verify``."""
        ...

    def commit(self, steps: Tensor, track_steps: Tensor, *, after_event: Any = None) -> None:
        """After the last ``verify``: commit each lane's recurrent state after ``steps[i]`` into its
        running slot, and after ``track_steps[i]`` (``>= 0``) into its tracking slot. When
        ``after_event`` is given, an asynchronous commit waits on it before reading ``steps`` and
        ``track_steps``, and **must** order subsequent work on the caller's current CUDA stream
        after commit completion (e.g. ``current_stream.wait_event(done_event)``) before returning."""
        ...


@runtime_checkable
class DevSpecPlanService(Protocol):
    """Optional device-resident speculative graph replay methods on ``plan@1`` (2-step async overlap).

    All methods taking ``sync_bucket`` share the ``PlanService.verify`` semantics: ``0`` picks the
    smallest local bucket >= ``n``, ``> 0`` enforces a cross-rank minimum bucket floor, and ``< 0``
    declines graph replay (returning ``False`` / ``None``)."""

    @property
    def supports_greedy_verify(self) -> bool:
        """Whether at least one captured verify graph runs ``GreedyVerifyModel`` in-graph."""
        ...

    @property
    def replayed_greedy(self) -> bool:
        """Whether the most recent ``verify`` / ``verify_dev`` replay returned greedy token IDs."""
        ...

    @property
    def has_replayed_extend(self) -> bool:
        """Whether the most recent verify replay has an attached captured draft-extend graph."""
        ...

    def supports_dev_spec(self, n: int, steps: int, *, sync_bucket: int = 0) -> bool: ...

    def draft_chain_dev(self, batch: PersistentBatch, n: int, idx_dev: Tensor,
                        start_dev: Tensor, *, sync_bucket: int = 0) -> Tensor | None: ...

    def draft_decode_dev(self, batch: PersistentBatch, n: int, idx_dev: Tensor, input_ids: Tensor,
                         positions: Tensor, hidden: Tensor, *, sync_bucket: int = 0) -> tuple[Tensor, Tensor] | None: ...

    def verify_dev(self, batch: PersistentBatch, rids: Sequence[int], idx_dev: Tensor, start_dev: Tensor,
                   start_lb: Sequence[int], input_ids: Tensor, positions: Tensor,
                   *, sync_bucket: int = 0, greedy: bool = False) -> tuple[Tensor, Tensor] | None: ...

    def draft_extend_fast(self, n: int, input_ids: Tensor, last_index: Tensor) -> tuple[Tensor, Tensor] | None: ...


class Backend(Protocol):
    """A layer execution backend managed by ``core.plan`` (stage2-contract.md §8). The backend
    prepares step metadata, runs the layer's computation and updates its state kind; the worker
    orders steps and the plan owns graphs.

    ``prepare`` runs outside any graph, once per step and for that step's plan (``key``). It is not
    limited to the host: it may call a library's planning, enqueue copies or update device tables,
    writing into the backend's own fixed buffers in the order of the step stream (§8.4). It never
    appends the step's K/V, advances a recurrent state or restores one; the worker's state copies
    do the restoring. ``forward`` runs the layer eagerly or under capture, with the metadata of the
    last ``prepare``. A mixed step runs as an extend, eagerly (§8.7).

    The fixed buffers are the graph's by-address dependencies (``binding``); the bucket and the
    selected solutions are by-value ones (§8.5, §9.3).

    A backend may optionally implement ``FetchBackend`` (``fetch(input_ids, positions)``) for
    pre-step cross-rank transfers outside CUDA graph capture, or ``CommitBackend``
    (``commit(steps, track_steps)``) for speculative verification state commits."""

    def release_graphs(self) -> object:
        """Drop the fixed buffers of the graph buckets (``binding`` moves on). The plan calls it once
        the graphs recorded over them are closed."""
        ...

    @property
    def binding(self) -> Binding: ...

    def resolve(self, states: Sequence[StateDecl]) -> Mapping[str, Mapping[str, str]]:
        """Once, at start (§5.5.3, §8.1): fix the solution of every kernel definition each phase calls,
        from the backend configured for that phase and the shapes in ``states`` (every layer's
        declarations); ``forward`` then calls only those. A backend named explicitly that has no
        fitting solution for one of them fails the start; ``auto`` may fall back to the reference.
        Returns, per phase, the backend asked for and each definition's solution, for the log; and
        under ``GRAPH`` the decode definitions' solutions in a captured step, ``""`` for one that
        has no capturable solution (the plan then records no graph)."""
        ...

    def prepare(self, batch: PersistentBatch, plan: BatchPlan, key: PlanKey) -> None: ...


@runtime_checkable
class CommitBackend(Protocol):
    """Optional backend capability for speculative post-accept recurrent state commit."""

    def commit(self, steps: Tensor, track_steps: Tensor) -> None:
        """Commit each lane's state after step ``steps[i]`` into its slot and where
        ``track_steps[i] >= 0`` after that step into its ``StateTrack`` slot. Implementations may
        also accept an optional keyword ``after_event: Any = None`` for async commit overlap; any
        implementation dispatching onto a side CUDA stream waiting on ``after_event`` **must** join
        back onto the caller's current CUDA stream (``current_stream.wait_event(done_event)``)
        before returning so subsequent step/copy/cache work is ordered after commit completion."""
        ...


@runtime_checkable
class DevSpecBackend(Protocol):
    """Optional backend capability for device-resident speculative graph preparation (async overlap)."""

    def can_prepare_spec_dev(self, v_bucket: int, steps: int, d_bucket: int) -> bool: ...

    def prepare_verify_graph_dev(
        self,
        batch: PersistentBatch,
        size: int,
        steps: int,
        rids: Sequence[int],
        idx_dev: Tensor,
        start_dev: Tensor,
        start_lb: Sequence[int],
    ) -> bool: ...


@runtime_checkable
class DevDraftBackend(Protocol):
    """Optional draft-backend capability for device-resident per-step draft graph preparation."""

    def prepare_draft_graph_dev(
        self,
        batch: PersistentBatch,
        size: int,
        idx_dev: Tensor,
        positions: Tensor,
    ) -> bool: ...


class DraftGraphLayout(Protocol):
    """Fixed device buffers a ``DraftChainGraphPlan`` updates in-graph across chain draft steps.
    ``out_loc`` must use ``int64`` whenever ``req_to_token`` uses ``int64`` physical slots."""

    @property
    def row_indices(self) -> Tensor: ...

    @property
    def out_loc(self) -> Tensor: ...

    @property
    def token_seq_lens(self) -> Tensor: ...


@runtime_checkable
class DraftChainBackend(Protocol):
    """Optional draft-backend capability for fusing ``D - 2`` chain draft forwards into one graph."""

    def supports_draft_chain_dev(self, device: Any) -> bool: ...

    def draft_graph_layout(self, size: int) -> DraftGraphLayout | None: ...

    def prepare_draft_chain_dev(self, batch: PersistentBatch, size: int, idx_dev: Tensor) -> bool: ...


@runtime_checkable
class GreedyVerifyModel(Protocol):
    """Optional model capability for in-graph greedy argmax during speculative verify.

    Large-vocabulary or tensor-parallel models can implement this protocol so ``VerifyGraphPlan``
    computes greedy predictions inside the captured CUDA graph (avoiding full-vocabulary logits
    materialization or AllGather), calling ``logits_from_hidden`` only for non-greedy steps.
    """

    def forward_verify_greedy_and_hidden(
        self, input_ids: Tensor, positions: Tensor, last_index: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run the target model over verify tokens and return ``(pred_tokens, final_hidden,
        target_hidden)``:
        - ``pred_tokens`` ``[T]`` (int64): in-graph greedy argmax token IDs;
        - ``final_hidden`` ``[T, H]``: pre-LM-head hidden states passed to ``logits_from_hidden``
          when a verify step runs non-greedy sampling;
        - ``target_hidden`` ``[T, ...]``: draft-conditioning hidden states returned to the drafter."""
        ...

    def logits_from_hidden(self, hidden: Tensor) -> Tensor:
        """Project ``final_hidden`` slices to full-vocabulary logits ``[T, V]`` for non-greedy steps."""
        ...


@runtime_checkable
class BlockDrafter(Protocol):
    """Optional parallel/block draft model hook exposed on ``model.block_drafter``.

    Unlike autoregressive chain drafters (which run ``D - 2`` sequential decode forwards and a
    post-verify draft extend), a block drafter emits all ``D - 1`` draft tokens per row in one
    call while reusing the executor's generic verification, sampling, 2-step async overlap, and
    post-accept pipeline.
    """

    def validate_spec_config(self, config: Any) -> int:
        """Validate ``spec.*`` config and return ``draft_tokens`` (> 0 when active, else 0)."""
        ...

    def supports_async_draft(self, batch_size: int) -> bool:
        """Whether ``step_draft`` can run asynchronously without host synchronization for ``batch_size`` rows."""
        ...

    def prefill_draft(
        self,
        rows: Sequence[int],
        starts: Sequence[int],
        counts: Sequence[int],
        sampled: Tensor,
        target_hidden: Tensor,
        *,
        sample_at: Sequence[int] | None = None,
    ) -> Tensor: ...

    def step_draft(
        self,
        idx: Tensor,
        starts: Tensor,
        accepts: Tensor,
        last_tokens: Tensor,
        target_hidden: Tensor,
    ) -> Tensor: ...

    def reset_rows(self, rows: set[int] | None = None) -> None: ...


@runtime_checkable
class FetchBackend(Protocol):
    """Optional backend capability for pre-step non-capturable fetches (e.g. cross-rank tables)."""

    def fetch(self, input_ids: Tensor, positions: Tensor) -> None: ...


class SpecCapabilities(msgspec.Struct, frozen=True):
    """Static capability flags declared by a ``SpecPlugin``."""

    skip_standard_draft_graphs: bool = False
    owns_draft_tokens: bool = False


@dataclass(slots=True)
class SpecDecodeContext:
    """Coarse-grained decode-step context passed to ``SpecPlugin.step_decode``."""

    batch: PersistentBatch
    plan: BatchPlan
    rows: list[int]
    positions: list[int]
    input_ids: Tensor
    state_track: tuple[list[int], list[int], list[int]]


@runtime_checkable
class SpecPlugin(Protocol):
    """Optional algorithm-specific speculative execution & CUDA-graph plugin exposed on ``model@1``.

    Model packages with custom speculative decoding (e.g. parallel/block drafters or fused draft
    CUDA graphs) expose ``model.spec_plugin`` implementing this protocol so ``core.plan`` and
    ``executors.pytorch`` stay model- and algorithm-agnostic.
    """

    @property
    def algorithm(self) -> str: ...

    @property
    def capabilities(self) -> SpecCapabilities: ...

    def validate_spec_config(self, config: Any) -> int:
        """Validate ``spec.*`` config and return ``draft_tokens`` (> 0 when active, else 0)."""
        ...

    def prepare_graphs(
        self,
        sizes: Sequence[int],
        steps: int,
        device: Any,
        batch: PersistentBatch,
        backends: Sequence[Backend],
        verify_graphs: Mapping[int, Any],
        catalog: Any,
    ) -> None: ...

    def capture_bucket(
        self, size: int, batch: PersistentBatch, model: Any, stores: Sequence[Any], recorder: Any
    ) -> None: ...

    def graph_summary(self) -> Mapping[str, Any]: ...

    def close_graphs(self) -> None: ...

    def settle(self) -> None: ...

    def prefill(
        self,
        plan: BatchPlan,
        rows: list[int],
        num_tokens: list[int],
        positions: list[int],
        input_ids: Tensor,
        pos: Tensor,
        last_index: Tensor,
    ) -> tuple[Tensor, Tensor]: ...

    def step_decode(self, ctx: SpecDecodeContext) -> tuple[Tensor, Tensor, Any]: ...


# ------------------------------------------------------------------ deprecated 0.1.0 layer protocols
# Kept for backward compatibility with 0.1.0 layer packages (e.g. layers-std). New layer packages
# should define layer-specific forward signatures inside their own package and implement Backend /
# CommitBackend from this module.


class AttentionBackend(Backend, Protocol):
    """Deprecated (0.1.0 compat): full attention layer backend signature."""

    def forward(self, layer: int, q: Tensor, k: Tensor, v: Tensor, num_heads: int, num_kv_heads: int,
                head_dim: int, scaling: float) -> Tensor: ...


class GDNBackend(Backend, Protocol):
    """Deprecated (0.1.0 compat): gated delta net layer backend signature."""

    def forward(self, layer: int, projected_qkvz: Tensor, projected_ba: Tensor, conv_weights: Tensor,
                bias: Tensor | None, activation: str, A_log: Tensor, dt_bias: Tensor, num_k_heads: int,
                num_v_heads: int, head_k_dim: int, head_v_dim: int) -> tuple[Tensor, Tensor]: ...

    def commit(self, steps: Tensor, track_steps: Tensor) -> None: ...


class PersistentBatch(Protocol):
    """``worker.batch@1``: the worker's copy of every running request, updated by deltas
    instead of rebuilt each step (vLLM V1's persistent batch). A cache: rebuilt empty after
    a reload, then filled by a full ``RowDelta`` (it reports ``Resync``), so reloading it
    drains nothing (``drain_on_reload = false``).

    Device-side tables (per row: positions, item ids of each state kind, the last sampled
    token) are updated with copies enqueued on the step stream, so the step still running
    on the device keeps reading the values it was launched with (one step of overlap).

    A rebuild loses the last sampled tokens too: the scheduler gives each row's next input
    token itself until the row has run again (``BatchPlan.from_previous``). It has them: the
    rebuild happens while paused, after ``quiesce()`` collected every result.

    The device tables follow SGLang's ``HybridReqToTokenPool``: ``binding`` holds ``req_to_token``
    (``[rows + 1, max_context_len]`` token slots of the paged kind, ``int32`` while physical slots
    fit in signed 32-bit and ``int64`` above, row ``r`` at index ``r + 1``,
    index 0 the padding row), ``slots.<kind>`` (``[rows + 1]``, ``int32`` or ``int64``, the item of
    each slot kind, as ``req_index_to_mamba_index_mapping``) and ``last_token`` (``[rows + 1]``).
    Like rows, items are shifted by one: item ``i`` is page ``i + 1`` (token slots
    ``(i + 1) * page_size + j``) or slot ``i + 1`` of the store, so the padding row's zeros point
    at the padding items (``StateStore``)."""

    @property
    def binding(self) -> Binding: ...

    def prepare(self, kinds: Sequence[str]) -> None:
        """Allocate the ``slots.<kind>`` tables of ``kinds`` now rather than at the first item of
        each: a graph records the tables' addresses."""
        ...

    def check(self, delta: RowDelta, plan: BatchPlan) -> str:
        """Why the plan cannot run on the batch the delta leaves (built or rebuilt and not yet
        given a full delta, an unknown row, a ``from_previous`` row without a token): the
        ``Resync`` reason; ``""`` when it can. Changes nothing."""
        ...
    def apply(self, delta: RowDelta, state: StateOps) -> None:
        """Rows and item ids; the stores run ``state.copy`` themselves. A delta beyond the batch's
        limits (its rows, the tokens one row holds) raises and changes nothing: the scheduler
        admitted what this worker cannot hold, which a full delta would not mend."""
        ...

    def track(self, kind: str) -> tuple[list[int], list[int], list[int]]:
        """The step's ``StateTrack`` of ``kind`` (rows, destination items, positions), for the
        backends' ``prepare``."""
        ...

    def ids(self, kind: str) -> Mapping[int, Sequence[int]]:
        """Host-side item ids per row, for the backends' ``prepare``."""
        ...
    def sampling(self, rows: Sequence[int]) -> list[SamplingParams]: ...
    def record(self, rows: Sequence[int], tokens: Tensor) -> None:
        """The tokens just sampled for ``rows``, which ``from_previous`` reads next."""
        ...

    # Speculation (doc/specs/mtp.md): ``spec.drafts`` ``[rows + 1, D - 1]`` and ``spec.hidden``
    # ``[rows + 1, hidden]`` in ``binding``, a row's drafts for its next verify and the draft model's
    # hidden state they continue from.

    def prepare_spec(self, draft_tokens: int, hidden_size: int, dtype: str) -> None:
        """Allocate the speculation tables (once; they keep their addresses)."""
        ...

    def committed(self, row: int) -> int | None:
        """Where the row is, as its last speculative step left it (``None``: not since it was added)."""
        ...

    def has_drafts(self, row: int) -> bool:
        """The row's ``spec.drafts`` and ``spec.hidden`` are its own, from its last step."""
        ...

    def speculated(self, rows: Sequence[int], committed: Sequence[int]) -> None:
        """A speculative step left ``rows`` at ``committed`` with drafts for their next verify."""
        ...


@runtime_checkable
class AsyncSpecBatch(Protocol):
    """Optional typed seam on ``worker.batch@1`` for device-resident speculative overlap."""

    @property
    def max_rows(self) -> int: ...

    def has_row(self, row: int) -> bool:
        """Whether ``row`` is currently present in the persistent batch."""
        ...

    def mark_previous(self, rows: Sequence[int]) -> None:
        """Mark ``rows`` as having a device-updated ``last_token`` ready for ``from_previous``."""
        ...

    def record_dev(self, rows: Sequence[int], index_plus1: Tensor, tokens: Tensor) -> None:
        """Write ``tokens`` into ``last_token[index_plus1]`` and mark ``rows`` as having previous."""
        ...

    def can_advance_spec(
        self,
        delta: RowDelta,
        plan: BatchPlan,
        state: StateOps | None,
        draft_tokens: int,
        pending_ub: Mapping[int, int],
        pending_drafts: AbstractSet[int],
        dev_seeded: AbstractSet[int],
    ) -> bool:
        """Whether every row in ``plan`` fits within context and mounted-page bounds without
        settling in-flight speculative steps first."""
        ...
