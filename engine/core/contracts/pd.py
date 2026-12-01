"""Contracts for Prefill/Decode (PD) disaggregation across independent RSInfer engines.

These structs live outside every unit directory so frontend, scheduler, worker transfer
state, and the cluster PD router can share wire definitions without cross-unit imports.
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal, Protocol

import msgspec


class StoreLayout(msgspec.Struct, frozen=True):
    """Deterministic byte geometry of one state store kind (e.g. ``kv.paged`` or ``gdn.slots``)."""

    kind: str
    item_nbytes: int
    tensors: tuple[tuple[str, tuple[int, ...], str, int], ...]
    """Sorted tuples of ``(tensor_key, per_item_shape, dtype_str, item_stride_bytes)``."""


class TransferSchema(msgspec.Struct, frozen=True):
    """Compatibility fingerprint checked on P <-> D handshake across heterogeneous engines."""

    protocol_version: int = 1
    model_id: str = ""
    weights_digest: str = ""
    page_size: int = 64
    stores: tuple[StoreLayout, ...] = ()
    compute_digest: str = ""
    shard_rank: int = 0
    shard_world_size: int = 1


def schema_digest(schema: TransferSchema) -> str:
    """Stable SHA-256 hex digest of a ``TransferSchema``."""
    return hashlib.sha256(msgspec.msgpack.encode(schema)).hexdigest()


class PDExportMeta(msgspec.Struct, frozen=True):
    """Attached to a prefill-leg request so P exports its KV + recurrent state for D."""

    transfer_id: str
    attempt_id: int = 1
    export_mode: Literal["transfer", "noop", "sink"] = "transfer"


class PDImportMeta(msgspec.Struct, frozen=True):
    """Attached to a decode-leg request so D pulls prefilled KV + recurrent state from P."""

    transfer_id: str
    attempt_id: int = 1
    owner_addr: str = ""
    expected_prompt_len: int = 0
    first_token: int | None = None
    import_mode: Literal["transfer", "mock_ready"] = "transfer"
    owner_engine_url: str = ""
    emit_first_token: bool = False
    """When True, D emits ``first_token`` through its own detokenizer stream before decoding
    remaining tokens so multi-byte/space detokenization matches Non-PD byte-for-byte."""
    synthetic_prompt: bool = False
    """True when placeholder prompt tokens (e.g. ``[1] * expected_prompt_len``) were synthesized
    because the caller omitted real prompt tokens; disables RadixTree prefix matching and insertion."""
    owner_addrs: tuple[str, ...] = ()
    """Per-rank P owner addresses for multi-rank TP domains (ordered by shard rank)."""


class PDRequest(msgspec.Struct, frozen=True):
    """Optional PD directive carried by ``NewRequest``."""

    export: PDExportMeta | None = None
    imp: PDImportMeta | None = None


class PDHandoff(msgspec.Struct, frozen=True):
    """Export completion descriptor emitted from P scheduler -> P frontend -> PD Router."""

    transfer_id: str
    attempt_id: int
    owner_addr: str
    session_id: str
    first_token: int
    prompt_len: int
    schema_digest: str
    transport: str
    owner_addrs: tuple[str, ...] = ()
    """Per-rank P owner addresses for multi-rank TP domains (ordered by shard rank)."""


class PDCommand(msgspec.Struct, frozen=True):
    """Scheduler -> worker ``state.pd_transfer`` control message (ZMQ DEALER/ROUTER)."""

    identity: str
    operation: Literal[
        "open_layerwise_export",
        "publish_export",
        "release_export",
        "start_import",
        "poll",
        "abort",
        "status",
    ]
    transfer_id: str = ""
    attempt_id: int = 1
    request_id: int = 0
    owner_addr: str = ""
    items: dict[str, list[int]] = {}
    prompt_len: int = 0
    first_token: int = -1
    import_mode: str = "transfer"
    ack_seq: int = 0
    """Highest monotonic ``PDReply.event_seq`` already received and processed by the scheduler."""
    num_layers: int = 0
    group_size: int = 0


class PDImportDone(msgspec.Struct, frozen=True):
    """Completed (or failed) D-side import reported back to D scheduler."""

    request_id: int
    transfer_id: str
    attempt_id: int
    first_token: int
    prompt_len: int
    error: str = ""
    transfer_ms: float = 0.0
    nbytes: int = 0


class PDExportReleased(msgspec.Struct, frozen=True):
    """Acknowledged (or expired/aborted) P-side export ready for ledger release."""

    transfer_id: str
    attempt_id: int
    reason: str = "done"


class PDReply(msgspec.Struct, frozen=True):
    """Worker ``state.pd_transfer`` -> scheduler control reply."""

    identity: str
    ok: bool
    error: str = ""
    session_id: str = ""
    owner_addr: str = ""
    transport: str = ""
    schema_digest: str = ""
    completed_imports: list[PDImportDone] = []
    released_exports: list[PDExportReleased] = []
    stats: dict[str, Any] = {}
    event_seq: int = 0
    """Monotonic sequence watermark of the latest event included in this ``poll`` reply."""


class SchedPDExtension(Protocol):
    """Optional scheduler-side PD extension (``sched.pd@1``) provided by ``pd-disagg``."""

    def role(self) -> str:
        """Live PD role for this engine: ``none | prefill | decode | symmetric``."""
        ...

    @property
    def client(self) -> Any:
        """Worker-side PD control client (``PDControlClient``) or ``None`` when unconfigured."""
        ...


class FrontendPDExtension(Protocol):
    """Optional frontend-side PD extension (``frontend.pd@1``) provided by ``pd-disagg``."""

    def role(self) -> str:
        """Advertised PD role for ``/pd/info``."""
        ...

    def status_endpoints(self) -> list[str]:
        """Worker ``state.pd_transfer`` ZMQ control endpoints queried by ``/pd/info``."""
        ...
