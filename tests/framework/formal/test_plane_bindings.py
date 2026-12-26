"""Protocol drift checks and the live configuration actually used by both scheduler units."""
from __future__ import annotations

import gc
import itertools
from types import SimpleNamespace
import re
from typing import get_args

import pytest

from core.change.types import WhenBusy
from core.contracts.ledger import Admitted, Reserved
from core.contracts.state import StateDecl
from core.contracts.records import (STEP_PLAN, STEP_RESULT, BatchPlan, Capacity, Resync, RowDelta,
                                    Sampled, StateOps, StepFailure, StepStats)
from core.contracts.requests import REQUESTS, TOKENS, Requests, TokenEvents
from core.sched.drain import Drain
from core.sched.unit import Unit
from core.state.alloc.unit import Unit as Alloc
from core.state.alloc.radix import RadixLedger, TRACKING_SLOTS
from core.worker.unit import DEPTH
from sched.reqs.unit import RequestTable
from tests.framework.formal.plane import Context, First, Pipe, configuration
from tests.framework.formal.replay import ROOT


def test_step_and_ledger_vocabularies() -> None:
    assert (STEP_PLAN, STEP_RESULT, REQUESTS, TOKENS) == (
        "sched.step_plan@1", "worker.step_result@1", "frontend.requests@1", "sched.tokens@1")
    sections = {
        RowDelta: ("sched.rows@1", "added removed full"),
        BatchPlan: ("sched.batch@1", "rows num_tokens positions tokens from_previous phase bucket draft_tokens "
                                     "next_tokens prompt_lengths"),
        StateOps: ("state.ops@1", "assign copy track"),
        Capacity: ("state.capacity@1", "items identity"),
        Sampled: ("worker.sampled@1", "rows counts tokens"),
        StepStats: ("worker.stats@1", "step host_us device_us idle_before_us"),
        StepFailure: ("worker.failure@1", "reason"),
        Resync: ("worker.resync@1", "reason"),
        Requests: ("frontend.batch@1", "new abort"),
        TokenEvents: ("sched.events@1", "identity requests offsets tokens finished errors"),
    }
    for cls, (section, fields) in sections.items():
        assert cls.SECTION == section
        assert cls.__struct_fields__ == tuple(fields.split())
    assert Admitted._fields == ("prefix", "items")
    assert Reserved._fields == ("items", "restore", "track", "snapshot")
    assert StateDecl.__struct_fields__ == tuple(
        "kind layer tensors lifetime tokens_per_item snapshot_every checkpoint_align checkpoint_mode slots_per_request".split())
    spec = (ROOT / "models" / "CapacityGate.tla").read_text()
    modes = re.search(r"^Modes == \{([^}]+)\}", spec, re.MULTILINE)
    assert modes and set(re.findall(r'"(\w+)"', modes[1])) == set(get_args(WhenBusy))
    assert DEPTH == TRACKING_SLOTS == 2


@pytest.mark.parametrize("draft,cache", list(itertools.product([0, 2, 3], [True, False])))
def test_live_contracts(monkeypatch: pytest.MonkeyPatch, draft: int, cache: bool) -> None:
    monkeypatch.setattr(gc, "set_threshold", lambda *args: None)
    ctx = Context()
    cfg = configuration(2, 2, draft, cache)
    cfg.update({"batch.max_rows": 3, "batch.max_context_len": 64})
    ctx.provide("proc.streams@1", SimpleNamespace(reader=lambda *a: Pipe(), writer=lambda *a: Pipe(),
                                                 writer_to=lambda *_: Pipe(), discard=lambda *_: None))
    ctx.provide("proc.control@1", SimpleNamespace(identity="v1"))
    ctx.provide("policy.order@1", First())
    ctx.provide("policy.compose@1", First())
    ctx.provide("sched.reqs@1", RequestTable())
    Alloc(ctx, cfg)
    s = Unit(ctx, cfg).loop
    assert ctx.use("sched.status@1") is ctx.use("proc.loop@1") is s
    assert isinstance(ctx.actions["drain"], Drain) and ctx.actions["drain"].loop is s
    assert s.domains == [[0, 1], [2, 3]] and s.settings.max_batch == 3
    assert s.settings.draft_tokens == draft and s._extent(5, 2) == 7 + 2*draft
    assert s.depth() == 1
    cfg["sched.overlap"] = True
    ctx.hooks["sched.overlap"](True)
    assert s.depth() == DEPTH
    assert ctx.use("ledger@1") is s.ledgers[0] and s.ledgers[0] is not s.ledgers[1]
    for led in s.ledgers:
        assert isinstance(led, RadixLedger) == cache
        if isinstance(led, RadixLedger):
            assert led.align == 2 and led.decode_grid == 4 and led.checkpoint_mode == "track"


def test_bad_grid_precedes_any_allocation() -> None:
    ctx = Context()
    with pytest.raises(ValueError, match="at least"):
        Alloc(ctx, configuration(1, 1, 5, True))
    assert not ctx.services
