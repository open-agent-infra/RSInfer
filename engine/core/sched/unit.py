"""``core.sched``: the scheduler host's loop unit (``proc.loop@1``), wired to its host's channels.

Readers it owns: ``requests`` (from the frontend host) and ``results.<rank>`` (from each worker).
Writers: to each worker's reader ``plans``, and to the token reader of each frontend's
``ReturnRoute``. The rank of a worker is its place in ``sched.workers``; ``sched.domains`` splits the
ranks, in that order, into scheduling domains of equal size, each with its ledger of
``ledger.domains@1``.
"""

from __future__ import annotations

import gc
from collections.abc import Sequence
from typing import Any, cast

import msgspec

from core.common.ids import HostId, ProcId
from core.contracts.ledger import Ledger
from core.contracts.policy import COMPOSE, ORDER, ComposePolicy, OrderPolicy
from core.ipc.channels import Channels

from .drain import Drain
from .feedback import FeedbackWriter
from .loop import Scheduler, Settings, Table


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        # Raise Gen-0/1/2 thresholds so large multi-hundred-request decode batches never trigger a
        # ~180 ms Gen-2 heap scan mid-window; Gen-0 is collected explicitly when the loop goes idle.
        gc.set_threshold(100_000, 50, 50)
        workers = msgspec.convert(config["sched.workers"], list[ProcId])
        if not workers:
            raise ValueError("sched.workers lists no worker")
        if len(workers) % config["sched.domains"]:
            raise ValueError(f"sched.domains = {config['sched.domains']} does not divide the {len(workers)} worker(s) "
                             "of sched.workers")
        channels = cast(Channels, ctx.use("proc.streams@1"))
        control = ctx.use("proc.control@1")
        settings = Settings(max_batch=min(config["sched.max_batch"], config["batch.max_rows"]),
                            max_context=config["batch.max_context_len"], token_budget=config["sched.token_budget"],
                            step_timeout_s=config["sched.step_timeout_s"],
                            quiesce_timeout_s=config["sched.quiesce_timeout_s"],
                            frontend_timeout_s=config["sched.frontend_timeout_s"],
                            idle_wait_s=config["sched.idle_wait_s"], asleep=config["holder.sleep"],
                            log_admission=config["sched.log_admission"],
                            draft_tokens=config["spec.num_draft_tokens"] if config["spec.algorithm"] else 0,
                            page_size=int(config["state.kv.page_size"]))
        pd_ext = ctx.get("sched.pd@1")
        pd_role = pd_ext.role if pd_ext is not None else (lambda: "none")
        pd_client = pd_ext.client if pd_ext is not None else None
        _pd_layerwise = getattr(pd_ext, "layerwise", None) or (lambda: False)
        _pd_layerwise_group_size = getattr(pd_ext, "layerwise_group_size", None) or (lambda: 4)
        self.loop = Scheduler(
            table=cast(Table, ctx.use("sched.reqs@1")), ledgers=cast(Sequence[Ledger], ctx.use("ledger.domains@1")),
            order=cast(OrderPolicy, ctx.use(ORDER)), compose=cast(ComposePolicy, ctx.use(COMPOSE)),
            requests=channels.reader("requests", HostId(config["sched.frontend_host"])),
            results=[channels.reader(f"results.{rank}", w.host) for rank, w in enumerate(workers)],
            plans=[channels.writer(w, "plans") for w in workers],
            tokens_to=channels.writer_to, discard=channels.discard, identity=lambda: str(control.identity),
            depth=lambda: 2 if config["sched.overlap"] else 1,
            overlap_lead_s=lambda: float(config["sched.overlap_lead_s"]),
            overlap_sat_tokens=lambda: int(config["sched.overlap_sat_tokens"]),
            prefill_coalesce_s=lambda: float(config["sched.prefill_coalesce_s"]),
            prefill_interval=lambda: int(config["sched.prefill_interval"]),
            prefill_occupancy_target=lambda: int(config["sched.prefill_occupancy_target"]),
            balance_prefill=lambda: bool(config["sched.balance_prefill"]),
            balance_rows=lambda: bool(config["sched.balance_rows"]),
            sync_bucket=lambda: bool(config["sched.sync_bucket"]),
            pd_role=pd_role,
            pd_client=pd_client,
            pd_layerwise=_pd_layerwise,
            pd_layerwise_group_size=_pd_layerwise_group_size,
            cap_free_rows_by_ledger=lambda: bool(config["sched.cap_free_rows_by_ledger"]),
            settings=settings)
        if config["sched.feedback_path"]:
            self.loop.feedback = FeedbackWriter(
                config["sched.feedback_path"],
                config["sched.feedback_interval_ms"],
                config["alloc.radix_cache"],
                metrics_log_interval_s=lambda: float(config["sched.metrics_log_interval_s"]),
            )
        for key in ("sched.overlap", "sched.overlap_lead_s", "sched.overlap_sat_tokens", "sched.prefill_coalesce_s",
                    "sched.prefill_interval", "sched.prefill_occupancy_target", "sched.balance_prefill",
                    "sched.balance_rows", "sched.sync_bucket", "sched.cap_free_rows_by_ledger",
                    "sched.metrics_log_interval_s"):
            ctx.on_config(key, lambda value: None)  # read when planning: no reload needed
        ctx.on_action("drain", Drain(self.loop))  # a change applies to an empty engine
        ctx.provide("proc.loop@1", self.loop)
        ctx.provide("sched.status@1", self.loop)
