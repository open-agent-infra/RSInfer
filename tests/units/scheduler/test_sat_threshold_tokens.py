"""Unit tests for live ``sched.overlap_sat_tokens`` pacing during overlapped prefill."""

from __future__ import annotations

from tests.units.scheduler.support import bed, request


def test_overlap_sat_tokens_live_override_controls_overlap_deferral() -> None:
    # Default overlap_sat_tokens=0 -> budget // 2 = 8: a 10-token queued request (>= 8) dispatches immediately
    # even while step 1 prefill is still in flight (delay_s=1.5s) and far from eta - lead_s.
    with bed(
        ranks=1,
        token_budget=16,
        overlap=True,
        delay_s=1.5,
        config={"sched.overlap_lead_s": 0.20, "sched.overlap_sat_tokens": 0},
    ) as b:
        b.client.send([request(1, list(range(1, 13)), 1)])
        b.run_until(lambda: len(b.engine.loop.flights) == 1)

        b.engine.loop._prefill_tok_s = 5.0  # eta = 12 / 5.0 = 2.4s >> lead_s (0.20s)
        b.client.send([request(2, list(range(20, 30)), 1)])  # 10 tokens >= budget // 2 (8)
        b.run_until(lambda: len(b.engine.loop.flights) == 2)

    # Explicit overlap_sat_tokens=16 (full budget): 10 queued prompt tokens (< 16) defers while far from eta - lead_s,
    # then immediately dispatches once arrival of 8 more tokens pushes queued total >= 16!
    with bed(
        ranks=1,
        token_budget=16,
        overlap=True,
        delay_s=1.5,
        config={"sched.overlap_lead_s": 0.20, "sched.overlap_sat_tokens": 16},
    ) as b:
        b.client.send([request(1, list(range(1, 13)), 1)])
        b.run_until(lambda: len(b.engine.loop.flights) == 1)

        b.engine.loop._prefill_tok_s = 5.0
        b.client.send([request(2, list(range(20, 30)), 1)])  # 10 tokens < 16
        b.run_until(lambda: b.engine.table.get(2) is not None)
        b.engine.loop.step()
        assert len(b.engine.loop.flights) == 1

        # Arrival of 8 more tokens -> 10 + 8 = 18 >= 16 -> immediately dispatches step 2!
        b.client.send([request(3, list(range(40, 48)), 1)])
        b.run_until(lambda: len(b.engine.loop.flights) == 2)


def test_multidomain_routing_preserves_prefix_hit_priority_by_default_and_opts_into_row_balance() -> None:
    """Default multi-domain routing prefers prefix cache hits over free rows; ``sched.balance_rows=True`` opts in."""
    from types import SimpleNamespace

    from core.sched.loop import Scheduler, Settings

    def pick_domain(balance_rows: bool) -> int:
        class _Ledger:
            align = 1

            def __init__(self, hit: int) -> None:
                self._hit = hit

            def fits(self, extent: int) -> bool:
                del extent
                return True

            def match(self, rid: int, prompt: list[int]) -> int:
                del rid, prompt
                return self._hit

        sched = Scheduler(
            table=SimpleNamespace(),  # type: ignore[arg-type]
            ledgers=[_Ledger(4096), _Ledger(0)],  # type: ignore[list-item]
            order=SimpleNamespace(),  # type: ignore[arg-type]
            compose=SimpleNamespace(),  # type: ignore[arg-type]
            requests=SimpleNamespace(),  # type: ignore[arg-type]
            results=[SimpleNamespace(generation=0), SimpleNamespace(generation=0)],  # type: ignore[list-item]
            plans=[SimpleNamespace(generation=0), SimpleNamespace(generation=0)],  # type: ignore[list-item]
            tokens_to=lambda _r: SimpleNamespace(),  # type: ignore[arg-type,return-value]
            discard=lambda _r: None,
            identity=lambda: "id",
            balance_rows=lambda: balance_rows,
            settings=Settings(max_batch=8),
        )
        req = SimpleNamespace(input=SimpleNamespace(request=1, max_tokens=16), prompt_tokens=list(range(4096)))
        views = [SimpleNamespace(free_rows=3), SimpleNamespace(free_rows=4)]
        domain, _, _ = sched._route(req, views, [3, 4], [0, 0])  # type: ignore[arg-type]
        return domain

    assert pick_domain(balance_rows=False) == 0  # prefix hit 4096 beats 4 vs 3 free rows by default
    assert pick_domain(balance_rows=True) == 1   # opt-in row balance prefers 4 free rows over 3


def test_multidomain_sync_bucket_is_opt_in() -> None:
    """Default ``sched.sync_bucket=False`` keeps ``BatchPlan.bucket == 0`` on multi-domain setups."""
    from typing import Any

    for sync_bucket, expect_prefill_bucket in ((False, 0), (True, -1)):
        with bed(
            ranks=2,
            token_budget=16,
            overlap=False,
            config={"sched.domains": 2, "sched.sync_bucket": sync_bucket},
        ) as b:
            seen: list[tuple[str, int]] = []
            orig_record = b.engine.loop._record

            def spy_record(step: Any, *, bucket: int = 0) -> Any:
                if step.rows:
                    phase = "prefill" if step.prefills else "decode"
                    seen.append((phase, bucket))
                return orig_record(step, bucket=bucket)

            b.engine.loop._record = spy_record  # type: ignore[method-assign]
            b.client.send([request(1, list(range(1, 5)), 2)])
            b.run_until(b.finished(1), timeout=30)
            prefills = [bkt for ph, bkt in seen if ph == "prefill"]
            decodes = [bkt for ph, bkt in seen if ph == "decode"]
            assert prefills and decodes
            assert all(bkt == expect_prefill_bucket for bkt in prefills)
            if sync_bucket:
                assert all(bkt >= 1 for bkt in decodes)
            else:
                assert all(bkt == 0 for bkt in decodes)


def test_single_domain_prefill_interval_preserves_master_short_request_admission() -> None:
    """Single-domain ``sched.prefill_interval > 0`` admits a short waiting prompt on step 2 (not after ``interval`` decode steps)."""
    from typing import Any

    with bed(
        ranks=1,
        token_budget=16,
        overlap=False,
        delay_s=0.15,
        config={"sched.prefill_interval": 8},
    ) as b:
        phases: list[tuple[int, str, list[int]]] = []
        orig_record = b.engine.loop._record

        def spy_record(step: Any, *, bucket: int = 0) -> Any:
            if step.rows:
                phase = "prefill" if step.prefills else "decode"
                phases.append((step.epoch, phase, sorted(step.rows.values())))
            return orig_record(step, bucket=bucket)

        b.engine.loop._record = spy_record  # type: ignore[method-assign]
        b.client.send([request(1, list(range(1, 13)), 10)])
        b.run_until(lambda: len(b.engine.loop.flights) == 1)
        # While step 1 prefill is in flight, submit a 4-token request (< 3/4 * budget).
        b.client.send([request(2, list(range(20, 24)), 2)])
        b.run_until(b.finished(1, 2), timeout=30)
        # Step 2 must immediately admit request 2 as prefill/mixed (matching master@ae922fe).
        assert phases[1][0] == 2 and phases[1][1] == "prefill" and 2 in phases[1][2]
