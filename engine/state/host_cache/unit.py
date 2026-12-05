"""``state.host_cache``: the worker's host tier of the prefix cache (L2), and its client of the shared
store (L3, Mooncake Store), as ``state.host_cache@1`` (doc/specs/2026-11-27-hicache.md).

A state unit that needs only the weights: a reload of anything that computes (models, layers,
kernels, plans, the executor) or schedules keeps what the host memory holds and the store's client
with its registered memory. ``executors.pytorch`` attaches the state stores and detaches them when it
goes; the scheduler host's ledger (``core.state.alloc``) sends the commands, on this process's reader
``hicache``, and gets the answers on its reader ``hicache.<rank>``.

With ``pd.mode`` it also moves prompts' checkpoints between the workers of a prefill and a decode
engine (``pd.py``, doc/specs/2026-11-27-pd-disaggregation.md), with or without host memory.

Off (``hicache.capacity_bytes`` 0, no ``pd.mode``) or asleep (``holder.sleep``), it provides a cache
that does nothing.
"""

from __future__ import annotations

from typing import Any

import msgspec

from core.common.ids import ProcId
from core.contracts.cache import COMMANDS, replies

from .cache_service import DisabledHostCache, HostCacheService, Settings
from .mooncake_store import L3Settings, MooncakeL3Store
from .pd import PdSettings, PdTransport

STORAGES = ("", "mooncake")
PD_MODES = ("", "prefill", "decode")


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        capacity = config["hicache.capacity_bytes"]
        if capacity < 0:
            raise ValueError(f"hicache.capacity_bytes = {capacity} must be 0 (off) or positive")
        mode = config["pd.mode"]
        if mode not in PD_MODES:
            raise ValueError(f"pd.mode = {mode!r}: one of {list(PD_MODES)}")
        if (not capacity and not mode) or config["holder.sleep"]:
            ctx.provide("state.host_cache@1", DisabledHostCache())
            return
        storage = config["hicache.storage"] if capacity else ""
        if storage not in STORAGES:
            raise ValueError(f"hicache.storage = {storage!r}: one of {list(STORAGES)}")
        ratio = config["hicache.direct_slot_ratio"]
        if capacity and not 0 < ratio < 1:
            raise ValueError(f"hicache.direct_slot_ratio = {ratio} must be between 0 and 1")
        if storage == "mooncake" and not config["hicache.mooncake_master"]:
            raise ValueError("hicache.storage = mooncake needs hicache.mooncake_master (host:port)")
        scheduler = msgspec.convert(config["worker.scheduler"], ProcId)
        streams = ctx.get("proc.streams@1")
        if streams is None:
            raise RuntimeError("the host cache talks to the scheduler host over proc.streams@1, which this process lacks")
        rank = ctx.instance.proc.index
        pd = None
        if mode:
            pd = PdTransport(PdSettings(
                config["pd.transfer_backend"], config["pd.transfer_bind"], config["pd.transfer_host"],
                config["pd.transfer_port"], config["pd.transfer_protocol"], config["pd.ib_device"],
                config["pd.abort_timeout_s"]), rank)
        l3 = None
        if storage == "mooncake":
            l3 = MooncakeL3Store(L3Settings(
                config["hicache.mooncake_master"], config["hicache.mooncake_metadata_server"],
                config["hicache.mooncake_protocol"], config["hicache.mooncake_device"],
                config["hicache.mooncake_local_hostname"], config["hicache.mooncake_segment_bytes"],
                config["hicache.mooncake_buffer_bytes"], config["hicache.mooncake_retry_s"]))
        service = HostCacheService(Settings(capacity, ratio, config["hicache.namespace"], config["hicache.io_threads"]),
                                   ctx.use("state.weights@1"), streams.reader(COMMANDS, scheduler.host),
                                   streams.writer(scheduler, replies(rank)), l3=l3, pd=pd)
        ctx.effect(lambda: service.close, label="host cache")
        ctx.provide("state.host_cache@1", service)
