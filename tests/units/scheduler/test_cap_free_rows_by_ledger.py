"""Unit tests for ``sched.cap_free_rows_by_ledger`` and ``waiting_scan_stats`` telemetry."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from core.contracts.columns import Column
from core.contracts.requests import NewRequest
from core.sched.feedback import FeedbackWriter, diff_step_stats_samples
from core.sched.loop import Scheduler, Settings
from sched.reqs.unit import RequestTable


class _StubLedger:
    align = 1
    ready = True

    def __init__(self, max_requests: int | None) -> None:
        self._max_requests = max_requests
        self.match_calls = 0
        self.prepare_calls = 0

    @property
    def max_requests(self) -> int | None:
        return self._max_requests

    def fits(self, extent: int) -> bool:
        del extent
        return True

    def match(self, rid: int, prompt: Any) -> int:
        del rid, prompt
        self.match_calls += 1
        return 0

    def prepare_waiting(self, rid: int, prompt: Any) -> bool:
        del rid, prompt
        self.prepare_calls += 1
        return False

    def cache_stats(self) -> dict[str, int]:
        return {}

    def kv_token_capacity(self) -> tuple[int, int] | None:
        return None


class _StubChannel:
    generation = 0

    def read(self, timeout: float = 0.0) -> Any:
        del timeout
        return None

    def write(self, item: Any, timeout: float = 0.0) -> bool:
        del item, timeout
        return True


def _make_scheduler(
    tmp_path: Path,
    *,
    max_batch: int,
    max_requests: int | None,
    cap_enabled: list[bool],
) -> tuple[Scheduler, _StubLedger, RequestTable, Path]:
    table = RequestTable()
    ledger = _StubLedger(max_requests)
    fb_path = tmp_path / "feedback.json"
    sched = Scheduler(
        table=table,
        ledgers=[cast(Any, ledger)],
        order=cast(Any, SimpleNamespace(order=lambda cs: [c.request for c in cs])),
        compose=cast(Any, SimpleNamespace(compose=lambda v: [])),
        requests=cast(Any, _StubChannel()),
        results=[cast(Any, _StubChannel())],
        plans=[cast(Any, _StubChannel())],
        tokens_to=lambda addr: cast(Any, _StubChannel()),
        discard=lambda addr: None,
        identity=lambda: "test-id",
        cap_free_rows_by_ledger=lambda: cap_enabled[0],
        settings=Settings(max_batch=max_batch, token_budget=2048),
    )
    sched.feedback = FeedbackWriter(str(fb_path), 1, True)
    return sched, ledger, table, fb_path


def _add_requests(table: RequestTable, *, active: int, waiting: int) -> None:
    for i in range(active):
        req = table.add(NewRequest(i + 1, Column.of("i64", [1, 2, 3, 4]), max_tokens=16)).unwrap()
        req.row = i
        req.computed = 4
    for j in range(waiting):
        table.add(NewRequest(active + j + 1, Column.of("i64", [5, 6, 7, 8]), max_tokens=16)).unwrap()


def test_cap_free_rows_by_ledger_skips_saturated_waiting_scans(tmp_path: Path) -> None:
    cap_flag = [False]
    sched, ledger, table, fb_path = _make_scheduler(tmp_path, max_batch=64, max_requests=25, cap_enabled=cap_flag)
    _add_requests(table, active=25, waiting=40)

    # Default OFF: legacy behavior sees 64 - 25 = 39 free rows and scans all 40 waiting requests.
    _, views_off = sched._view({}, {})
    assert views_off[0].free_rows == 39
    assert ledger.match_calls == 40
    assert ledger.prepare_calls == 40
    assert sched.feedback is not None
    assert sched.feedback.view_calls == 1
    assert sched.feedback.waiting_seen_total == 40
    assert sched.feedback.route_match_calls == 40
    assert sched.feedback.prepare_waiting_calls == 40

    sched.feedback.next_sample = 0.0
    sched.feedback.sample(sched)
    s0 = json.loads(fb_path.read_text())

    # Live ON: active == max_requests (25) -> free_rows == 0, zero radix match & zero L2 prepare scans!
    cap_flag[0] = True
    _, views_on = sched._view({}, {})
    assert views_on[0].free_rows == 0
    assert len(views_on[0].waiting) == 40
    assert ledger.match_calls == 40
    assert ledger.prepare_calls == 40

    sched.feedback.next_sample = 0.0
    sched.feedback.sample(sched)
    s1 = json.loads(fb_path.read_text())
    delta = diff_step_stats_samples(s0, s1)
    assert delta["waiting_scan_stats"]["view_calls"] == 1
    assert delta["waiting_scan_stats"]["waiting_seen_total"] == 40
    assert delta["waiting_scan_stats"]["route_match_calls"] == 0
    assert delta["waiting_scan_stats"]["prepare_waiting_calls"] == 0
    assert delta["waiting_scan_stats"]["view_us_total"] >= 0.0


def test_cap_free_rows_by_ledger_still_admits_when_slot_frees(tmp_path: Path) -> None:
    cap_flag = [True]
    sched, ledger, table, _ = _make_scheduler(tmp_path, max_batch=64, max_requests=25, cap_enabled=cap_flag)
    _add_requests(table, active=24, waiting=5)

    _, views = sched._view({}, {})
    assert views[0].free_rows == 1
    assert ledger.match_calls == 5
    assert ledger.prepare_calls == 5


def test_cap_free_rows_manifest_is_default_off_live() -> None:
    manifest = tomllib.loads(
        (Path(__file__).resolve().parents[3] / "engine/core/sched/unit.toml").read_text()
    )
    cfg = manifest["config"]["sched.cap_free_rows_by_ledger"]
    assert cfg["type"] == "bool"
    assert cfg["default"] is False
    assert cfg["binding"] == "live"
