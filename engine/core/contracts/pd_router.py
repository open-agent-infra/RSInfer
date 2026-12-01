"""Contracts shared across the zero-GPU Cluster PD Router Engine units.

Separates persistent state (``state.pd_registry`` / ``pd.kv_dir@1``) from hot-reloadable
routing policy (``policy.pd_route@1``), online planner (``policy.pd_plan@1``), and HTTP
orchestrator (``pd.router@1``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import msgspec


class WorkerSnapshot(msgspec.Struct, frozen=True):
    """Point-in-time immutable view of one registered RSInfer Engine instance."""

    worker_id: str
    http_url: str
    control_addr: str = ""
    owner_addr: str = ""
    session_id: str = ""
    schema_digest: str = ""
    transport: str = ""
    model: str = ""
    num_ranks: int = 1
    rank_owner_addrs: tuple[str, ...] = ()
    kv_events_endpoint: str = ""
    kv_replay_endpoint: str = ""
    w_p: float = 1.0
    w_d: float = 0.0
    draining: bool = False
    healthy: bool = True
    active_p: int = 0
    active_d: int = 0
    inflight_p_tokens: int = 0
    free_kv_tokens: int = 0
    total_kv_tokens: int = 0
    last_error: str = ""


class CompletedSample(msgspec.Struct, frozen=True):
    """One completed request telemetry record used by the online PD planner."""

    ts: float
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    p_worker: str
    d_worker: str
    p_ms: float
    d_ms: float
    ttft_ms: float
    decode_batch: int = 1
    accepted_per_step: float = 1.0


class RouteDecision(msgspec.Struct, frozen=True):
    """Placement output for one request."""

    p_worker: WorkerSnapshot
    d_worker: WorkerSnapshot | None
    cached_tokens: int = 0
    local_fallback: bool = False
    trace: dict[str, Any] = {}


class PlanRecommendation(msgspec.Struct, frozen=True):
    """Online PD planner decision output."""

    should_switch: bool
    current_roles: dict[str, tuple[float, float]]
    proposed_roles: dict[str, tuple[float, float]]
    mean_gain: float = 0.0
    se_gain: float = 0.0
    reason: str = ""
    fitted: dict[str, Any] = {}


class PDRegistry(Protocol):
    def snapshot(self) -> list[WorkerSnapshot]: ...
    def get(self, worker_id: str) -> WorkerSnapshot | None: ...
    def register(
        self,
        worker_id: str,
        http_url: str,
        *,
        w_p: float = 1.0,
        w_d: float = 0.0,
        control_addr: str = "",
        owner_addr: str = "",
        session_id: str = "",
        schema_digest: str = "",
        transport: str = "",
        model: str = "",
        kv_events_endpoint: str = "",
        kv_replay_endpoint: str = "",
    ) -> WorkerSnapshot: ...
    def unregister(self, worker_id: str) -> bool: ...
    def update_probe(
        self,
        worker_id: str,
        *,
        healthy: bool,
        owner_addr: str = "",
        session_id: str = "",
        schema_digest: str = "",
        transport: str = "",
        model: str = "",
        num_ranks: int | None = None,
        rank_owner_addrs: Sequence[str] | None = None,
        free_kv_tokens: int | None = None,
        total_kv_tokens: int | None = None,
        last_error: str = "",
    ) -> None: ...
    def set_draining(self, worker_id: str, draining: bool) -> WorkerSnapshot: ...
    def roles_state(self) -> dict[str, Any]: ...
    def update_roles(
        self,
        roles: Mapping[str, tuple[float, float]],
        *,
        expected_epoch: int | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]: ...
    def reserve(
        self,
        p_id: str,
        d_id: str | None,
        uncached_tokens: int,
        block_hashes: Sequence[bytes] = (),
    ) -> None: ...
    def release_p(
        self,
        p_id: str,
        uncached_tokens: int,
        block_hashes: Sequence[bytes] = (),
    ) -> None: ...
    def release_d(self, d_id: str) -> None: ...
    def record_sample(self, sample: CompletedSample) -> None: ...
    def recent_samples(self, window_s: float = 600.0) -> list[CompletedSample]: ...
    def metrics(self) -> dict[str, Any]: ...


class KVDirectory(Protocol):
    def match_prefix(self, block_hashes: Sequence[bytes]) -> dict[str, tuple[int, int]]:
        """Map ``worker_id -> (recoverable_blocks, kv_blocks)`` for a prompt's block hash chain."""
        ...

    def stats(self) -> dict[str, Any]: ...


class PDRoutePolicy(Protocol):
    def pick(
        self,
        block_hashes: Sequence[bytes],
        prompt_len: int,
        max_tokens: int,
        *,
        page_size: int = 64,
    ) -> RouteDecision: ...


class PDPlanPolicy(Protocol):
    def evaluate(self) -> PlanRecommendation: ...
    def status(self) -> dict[str, Any]: ...
