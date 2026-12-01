"""WorkerStats samples come from the real scheduler's retirement and KV allocator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.units.scheduler.support import CAPACITY, PAGE, bed, request


def test_remaining_includes_unretired_prefill_and_releases_kv(tmp_path: Path) -> None:
    path = tmp_path / "feedback.json"
    config = {"sched.feedback_path": str(path), "sched.feedback_interval_ms": 1}
    samples: list[dict[str, Any]] = []
    with bed(ranks=1, token_budget=8, delay_s=0.003, config=config) as b:
        b.client.send([request(21, list(range(1, 34)), 4)])

        def done() -> bool:
            if path.exists():
                sample = json.loads(path.read_text())
                if sample["scheduler_stats_valid"] and (
                    not samples or samples[-1]["scheduler_stats_sequence"] < sample["scheduler_stats_sequence"]
                ):
                    samples.append(sample)
            return bool(samples and b.finished(21)() and b.idle()
                        and samples[-1]["num_free_token_capacity"] == CAPACITY["kv.paged"] * PAGE)

        b.run_until(done)
        assert b.errors() == []
    active = [s for s in samples if s["prefill_remaining_tokens"] > 0]
    assert active
    counts = [s["prefill_remaining_tokens"] for s in active]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] == 33 and any(0 < n < 33 for n in counts)
    assert all(s["num_total_token_capacity"] == CAPACITY["kv.paged"] * PAGE for s in samples)
    assert min(s["num_free_token_capacity"] for s in active) < samples[-1]["num_total_token_capacity"]
    assert samples[-1]["prefill_remaining_tokens"] == 0
    assert samples[-1]["rsinfer_prefix_cache_enabled"] == 0
    assert samples[-1]["rsinfer_admitted_prefix_tokens_total"] == 0

