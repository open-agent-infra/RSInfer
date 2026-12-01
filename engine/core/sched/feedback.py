"""Sample scheduler-owned request progress, retired worker StepStats, and KV allocator state."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
from collections.abc import Mapping
from pathlib import Path
import sys
import time
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

if TYPE_CHECKING:
    from .loop import Scheduler

type StepPhase = Literal["prefill", "mixed", "decode"]
type StatsStatus = Literal["ok", "missing", "mismatched"]

PHASES: tuple[StepPhase, ...] = ("prefill", "mixed", "decode")
TOKEN_BUCKETS: tuple[str, ...] = ("<512", "512_2047", "2048_8191", "8192_32767", ">=32768")

_INT_BUCKET_KEYS: tuple[str, ...] = (
    "steps",
    "steps_with_stats",
    "steps_missing_stats",
    "steps_mismatched_stats",
    "actual_rows_total",
    "actual_rows_with_stats",
    "prefill_rows_total",
    "decode_rows_total",
    "effective_input_tokens",
    "effective_input_tokens_with_stats",
    "prefill_input_tokens",
    "decode_input_tokens",
    "verify_positions",
    "sampled_tokens",
    "sampled_tokens_with_stats",
    "sched_elapsed_us",
)
_FLOAT_BUCKET_KEYS: tuple[str, ...] = (
    "device_us",
    "host_us",
    "idle_before_us",
)

STEP_STATS_SEMANTICS: Mapping[str, str] = MappingProxyType({
    "device_us": "worker CUDA-event span [begin, end] for the retired step, including intra-step kernel gaps",
    "host_us": "worker CPU time to apply delta, prepare batch, and launch kernels (separate from device_us)",
    "idle_before_us": "worker CUDA-event gap [prev_step.end, begin] before this step (separate from device_us)",
    "sched_elapsed_us": "scheduler monotonic retire interval max(0, now - max(flight.since, last_retire_at))",
    "effective_input_tokens": "sum(BatchPlan.num_tokens): prefill prompt chunk tokens + 1 input token per decode row",
    "actual_rows_total": "sum(len(BatchPlan.rows)): prefill_rows + decode_rows executed in retired steps",
})


def token_bucket_of(effective_input_tokens: int) -> str:
    if effective_input_tokens < 512:
        return "<512"
    if effective_input_tokens < 2048:
        return "512_2047"
    if effective_input_tokens < 8192:
        return "2048_8191"
    if effective_input_tokens < 32768:
        return "8192_32767"
    return ">=32768"


def _new_step_bucket() -> dict[str, int | float]:
    out: dict[str, int | float] = {k: 0 for k in _INT_BUCKET_KEYS}
    for fk in _FLOAT_BUCKET_KEYS:
        out[fk] = 0.0
    return out


def _serialize_bucket(bucket: Mapping[str, int | float]) -> dict[str, int | float]:
    out: dict[str, int | float] = {k: int(bucket[k]) for k in _INT_BUCKET_KEYS}
    for fk in _FLOAT_BUCKET_KEYS:
        out[fk] = round(float(bucket[fk]), 3)
    return out


def _diff_bucket(start: Mapping[str, Any] | None, end: Mapping[str, Any]) -> dict[str, int | float]:
    s = start or {}
    out: dict[str, int | float] = {}
    for k in _INT_BUCKET_KEYS:
        out[k] = int(end.get(k, 0)) - int(s.get(k, 0))
    for fk in _FLOAT_BUCKET_KEYS:
        out[fk] = round(float(end.get(fk, 0.0)) - float(s.get(fk, 0.0)), 3)
    return out


def diff_step_stats_samples(start: Mapping[str, Any], end: Mapping[str, Any]) -> dict[str, Any]:
    """Compute exact monotonic window deltas between two valid scheduler feedback snapshots."""
    if not start.get("scheduler_stats_valid") or not end.get("scheduler_stats_valid"):
        raise ValueError("both start and end feedback samples must have scheduler_stats_valid == 1")
    if start.get("scheduler_instance_id") != end.get("scheduler_instance_id"):
        raise ValueError("cannot diff feedback samples across different scheduler_instance_id values")
    if int(end["scheduler_stats_sequence"]) < int(start["scheduler_stats_sequence"]):
        raise ValueError("end sample sequence precedes start sample sequence")

    s_tot = start.get("step_stats_totals") or {}
    e_tot = end.get("step_stats_totals") or {}
    totals_delta = {
        k: int(e_tot.get(k, 0)) - int(s_tot.get(k, 0))
        for k in ("retired_steps", "steps_with_stats", "steps_missing_stats", "steps_mismatched_stats")
    }
    s_phase = start.get("step_stats_by_phase") or {}
    e_phase = end.get("step_stats_by_phase") or {}
    s_pref = start.get("prefill_by_tokens") or {}
    e_pref = end.get("prefill_by_tokens") or {}
    s_mix = start.get("mixed_by_tokens") or {}
    e_mix = end.get("mixed_by_tokens") or {}
    s_dec = start.get("decode_step_stats_by_rows") or {}
    e_dec = end.get("decode_step_stats_by_rows") or {}
    all_row_keys = sorted({*map(str, s_dec.keys()), *map(str, e_dec.keys())}, key=int)
    s_scan = start.get("waiting_scan_stats") or {}
    e_scan = end.get("waiting_scan_stats") or {}
    scan_delta: dict[str, int | float] = {
        "view_calls": int(e_scan.get("view_calls", 0)) - int(s_scan.get("view_calls", 0)),
        "waiting_seen_total": int(e_scan.get("waiting_seen_total", 0)) - int(s_scan.get("waiting_seen_total", 0)),
        "route_match_calls": int(e_scan.get("route_match_calls", 0)) - int(s_scan.get("route_match_calls", 0)),
        "prepare_waiting_calls": int(e_scan.get("prepare_waiting_calls", 0)) - int(s_scan.get("prepare_waiting_calls", 0)),
        "view_us_total": round(float(e_scan.get("view_us_total", 0.0)) - float(s_scan.get("view_us_total", 0.0)), 3),
    }

    return {
        "scheduler_instance_id": end["scheduler_instance_id"],
        "window_duration_ms": int(end["scheduler_stats_sample_time_ms"]) - int(start["scheduler_stats_sample_time_ms"]),
        "step_stats_semantics": dict(STEP_STATS_SEMANTICS),
        "step_stats_totals": totals_delta,
        "step_stats_by_phase": {p: _diff_bucket(s_phase.get(p), e_phase.get(p, {})) for p in PHASES},
        "prefill_by_tokens": {b: _diff_bucket(s_pref.get(b), e_pref.get(b, {})) for b in TOKEN_BUCKETS},
        "mixed_by_tokens": {b: _diff_bucket(s_mix.get(b), e_mix.get(b, {})) for b in TOKEN_BUCKETS},
        "decode_step_stats_by_rows": {rk: _diff_bucket(s_dec.get(rk), e_dec.get(rk, {})) for rk in all_row_keys},
        "waiting_scan_stats": scan_delta,
    }


def _remaining_prefill_tokens(scheduler: Scheduler, entry: Any) -> int:
    """Uncached prompt tokens still to compute for ``entry`` (subtracting cached prefix while waiting)."""
    pd_req = getattr(getattr(entry, "input", None), "pd", None)
    if pd_req is not None and pd_req.imp is not None:
        return 0
    prompt_tokens = entry.prompt_tokens
    prompt_len = len(prompt_tokens)
    computed = int(entry.computed)
    if computed >= prompt_len:
        return 0
    if getattr(entry, "row", None) is None:
        rid = getattr(getattr(entry, "input", None), "request", None)
        if isinstance(rid, int):
            cached = 0
            for ledger in scheduler.ledgers:
                lookup = getattr(ledger, "cached_prefix", None)
                if lookup is not None:
                    hit = int(lookup(rid, prompt_tokens))
                    if hit > cached:
                        cached = hit
            if cached > computed:
                computed = min(cached, max(0, prompt_len - 1))
    return prompt_len - computed


class FeedbackWriter:
    def __init__(
        self,
        path: str,
        interval_ms: int,
        prefix_cache: bool,
        metrics_log_interval_s: Callable[[], float] | float = 10.0,
    ) -> None:
        if interval_ms < 1:
            raise ValueError("sched.feedback_interval_ms must be positive")
        self.path = Path(path)
        self.tmp = self.path.with_name(f"{self.path.name}.{uuid4().hex}.tmp")
        self.interval_s = interval_ms / 1000
        self.next_sample = 0.0
        self.reported_error = False
        self.admitted_prefix_tokens = 0
        self.admitted_prompt_tokens = 0
        self.hbm_prefix_tokens = 0
        self.external_prefix_tokens = 0
        self.prefill_tokens_total = 0
        self.prefill_steps_total = 0
        self.prefill_elapsed_us_total = 0
        self.decode_tokens_total = 0
        self.decode_steps_total = 0
        self.decode_elapsed_us_total = 0
        self.spec_verify_steps_total = 0
        self.spec_proposed_tokens_total = 0
        self.spec_accepted_tokens_total = 0
        self.sequence = 0
        self.prefix_cache = prefix_cache
        self.decode_by_rows: dict[int, dict[str, int]] = {}
        self.retired_steps = 0
        self.steps_with_stats = 0
        self.steps_missing_stats = 0
        self.steps_mismatched_stats = 0
        self.step_stats_by_phase: dict[StepPhase, dict[str, int | float]] = {p: _new_step_bucket() for p in PHASES}
        self.prefill_by_tokens: dict[str, dict[str, int | float]] = {b: _new_step_bucket() for b in TOKEN_BUCKETS}
        self.mixed_by_tokens: dict[str, dict[str, int | float]] = {b: _new_step_bucket() for b in TOKEN_BUCKETS}
        self.decode_step_stats_by_rows: dict[int, dict[str, int | float]] = {}
        self.view_calls = 0
        self.waiting_seen_total = 0
        self.route_match_calls = 0
        self.prepare_waiting_calls = 0
        self.view_us_total = 0.0
        self.instance_id = uuid4().hex
        self._metrics_log_interval_s: Callable[[], float] = (
            metrics_log_interval_s
            if callable(metrics_log_interval_s)
            else (lambda v=float(metrics_log_interval_s): v)
        )
        self._last_log_mono = time.monotonic()
        self._last_idle_log_mono = self._last_log_mono
        self._last_log_snap: dict[str, int] = self._counter_snapshot()

    def _counter_snapshot(self) -> dict[str, int]:
        return {
            "admitted_prompt": self.admitted_prompt_tokens,
            "admitted_prefix": self.admitted_prefix_tokens,
            "hbm_prefix": self.hbm_prefix_tokens,
            "external_prefix": self.external_prefix_tokens,
            "prefill_tokens": self.prefill_tokens_total,
            "prefill_steps": self.prefill_steps_total,
            "prefill_us": self.prefill_elapsed_us_total,
            "decode_tokens": self.decode_tokens_total,
            "decode_steps": self.decode_steps_total,
            "decode_us": self.decode_elapsed_us_total,
            "spec_verify_steps": self.spec_verify_steps_total,
            "spec_proposed": self.spec_proposed_tokens_total,
            "spec_accepted": self.spec_accepted_tokens_total,
        }

    def record_admission(self, prompt_tokens: int, cached_tokens: int, restored_tokens: int = 0) -> None:
        prompt = max(int(prompt_tokens), 0)
        cached = min(max(int(cached_tokens), 0), prompt)
        restored = min(max(int(restored_tokens), 0), cached)
        self.admitted_prompt_tokens += prompt
        self.admitted_prefix_tokens += cached
        self.external_prefix_tokens += restored
        self.hbm_prefix_tokens += cached - restored

    def record_prefill(self, uncached_tokens: int, elapsed_us: int) -> None:
        self.prefill_tokens_total += max(int(uncached_tokens), 0)
        self.prefill_steps_total += 1
        self.prefill_elapsed_us_total += max(int(elapsed_us), 0)

    def record_view_scan(self, *, waiting_seen: int, route_match_calls: int,
                         prepare_waiting_calls: int, view_us: float) -> None:
        self.view_calls += 1
        self.waiting_seen_total += waiting_seen
        self.route_match_calls += route_match_calls
        self.prepare_waiting_calls += prepare_waiting_calls
        self.view_us_total += max(0.0, view_us)

    def record_decode(self, rows: int, sampled_tokens: int, elapsed_us: int) -> None:
        self.record_decode_step(rows, sampled_tokens, elapsed_us, record_rows_bucket=True)

    def record_decode_step(
        self,
        rows: int,
        sampled_tokens: int,
        elapsed_us: int,
        *,
        record_rows_bucket: bool = True,
    ) -> None:
        us = max(int(elapsed_us), 0)
        toks = max(int(sampled_tokens), 0)
        self.decode_tokens_total += toks
        self.decode_steps_total += 1
        self.decode_elapsed_us_total += us
        if record_rows_bucket:
            counters = self.decode_by_rows.get(rows)
            if counters is None:
                counters = self.decode_by_rows[rows] = {"steps": 0, "sampled_tokens": 0, "elapsed_us": 0}
            counters["steps"] += 1
            counters["sampled_tokens"] += toks
            counters["elapsed_us"] += us

    def record_spec_verify(self, verify_steps: int, proposed_tokens: int, accepted_tokens: int) -> None:
        self.spec_verify_steps_total += max(int(verify_steps), 0)
        self.spec_proposed_tokens_total += max(int(proposed_tokens), 0)
        self.spec_accepted_tokens_total += max(int(accepted_tokens), 0)

    def _maybe_log_metrics(self, now: float, data: dict[str, object]) -> None:
        try:
            interval = float(self._metrics_log_interval_s())
        except Exception:
            return
        if interval <= 0.0 or (now - self._last_log_mono) < interval:
            return
        dt = max(now - self._last_log_mono, 1e-6)
        cur = self._counter_snapshot()
        prev = self._last_log_snap
        d = {k: max(cur[k] - prev.get(k, 0), 0) for k in cur}
        running = int(data.get("num_running", 0))  # type: ignore[arg-type]
        waiting = int(data.get("num_waiting", 0))  # type: ignore[arg-type]
        has_activity = (
            running > 0 or waiting > 0 or d["decode_steps"] > 0 or d["prefill_steps"] > 0 or d["admitted_prompt"] > 0
        )
        if not has_activity and (now - self._last_idle_log_mono) < max(60.0, interval):
            return
        self._last_log_mono = now
        self._last_log_snap = cur
        if not has_activity:
            self._last_idle_log_mono = now

        tot_kv = int(data.get("num_total_token_capacity", 0))  # type: ignore[arg-type]
        free_kv = int(data.get("num_free_token_capacity", 0))  # type: ignore[arg-type]
        used_kv = max(tot_kv - free_kv, 0)
        kv_usage = (used_kv / tot_kv) if tot_kv > 0 else 0.0

        tot_gdn = int(data.get("num_total_gdn_slots", 0))  # type: ignore[arg-type]
        free_gdn = int(data.get("num_free_gdn_slots", 0))  # type: ignore[arg-type]
        used_gdn = max(tot_gdn - free_gdn, 0)
        gdn_usage = (used_gdn / tot_gdn) if tot_gdn > 0 else 0.0

        hit_total = (d["admitted_prefix"] / d["admitted_prompt"]) if d["admitted_prompt"] > 0 else 0.0
        hit_hbm = (d["hbm_prefix"] / d["admitted_prompt"]) if d["admitted_prompt"] > 0 else 0.0
        hit_ext = (d["external_prefix"] / d["admitted_prompt"]) if d["admitted_prompt"] > 0 else 0.0

        accept_len = (1.0 + d["spec_accepted"] / d["spec_verify_steps"]) if d["spec_verify_steps"] > 0 else 0.0
        accept_rate = (d["spec_accepted"] / d["spec_proposed"]) if d["spec_proposed"] > 0 else 0.0
        gen_tps = d["decode_tokens"] / dt
        prefill_tps = d["prefill_tokens"] / dt
        avg_dec_ms = (d["decode_us"] / d["decode_steps"] / 1000.0) if d["decode_steps"] > 0 else 0.0
        avg_pre_ms = (d["prefill_us"] / d["prefill_steps"] / 1000.0) if d["prefill_steps"] > 0 else 0.0
        role = data.get("pd_role", "none")
        pd_exp = int(data.get("pd_pending_exports", 0))  # type: ignore[arg-type]

        gdn_part = f" gdn_usage={gdn_usage:.3f} ({used_gdn}/{tot_gdn})" if tot_gdn > 0 else ""
        spec_part = f" accept_len={accept_len:.2f} accept_rate={accept_rate:.3f}" if d["spec_verify_steps"] > 0 else ""
        pd_part = f" pd_exports={pd_exp}" if role != "none" else ""
        print(
            f"core.sched: metrics role={role} running={running} waiting={waiting} "
            f"kv_usage={kv_usage:.3f} ({used_kv}/{tot_kv}){gdn_part} "
            f"cache_hit={hit_total:.3f} (hbm={hit_hbm:.3f} ext={hit_ext:.3f}){spec_part} "
            f"gen_tps={gen_tps:.1f} prefill_tps={prefill_tps:.1f} "
            f"avg_decode_ms={avg_dec_ms:.2f} avg_prefill_ms={avg_pre_ms:.2f}{pd_part}",
            file=sys.stderr,
            flush=True,
        )

    def _accumulate_bucket(
        self,
        bucket: dict[str, int | float],
        *,
        prefill_rows: int,
        decode_rows: int,
        prefill_input_tokens: int,
        decode_input_tokens: int,
        verify_positions: int,
        sampled_tokens: int,
        sched_elapsed_us: int,
        stats_status: StatsStatus,
        device_us: float = 0.0,
        host_us: float = 0.0,
        idle_before_us: float = 0.0,
    ) -> None:
        actual_rows = prefill_rows + decode_rows
        eff_tokens = prefill_input_tokens + decode_input_tokens
        bucket["steps"] = int(bucket["steps"]) + 1
        bucket["actual_rows_total"] = int(bucket["actual_rows_total"]) + actual_rows
        bucket["prefill_rows_total"] = int(bucket["prefill_rows_total"]) + prefill_rows
        bucket["decode_rows_total"] = int(bucket["decode_rows_total"]) + decode_rows
        bucket["effective_input_tokens"] = int(bucket["effective_input_tokens"]) + eff_tokens
        bucket["prefill_input_tokens"] = int(bucket["prefill_input_tokens"]) + prefill_input_tokens
        bucket["decode_input_tokens"] = int(bucket["decode_input_tokens"]) + decode_input_tokens
        bucket["verify_positions"] = int(bucket["verify_positions"]) + verify_positions
        bucket["sampled_tokens"] = int(bucket["sampled_tokens"]) + sampled_tokens
        bucket["sched_elapsed_us"] = int(bucket["sched_elapsed_us"]) + sched_elapsed_us
        if stats_status == "ok":
            bucket["steps_with_stats"] = int(bucket["steps_with_stats"]) + 1
            bucket["actual_rows_with_stats"] = int(bucket["actual_rows_with_stats"]) + actual_rows
            bucket["effective_input_tokens_with_stats"] = int(bucket["effective_input_tokens_with_stats"]) + eff_tokens
            bucket["sampled_tokens_with_stats"] = int(bucket["sampled_tokens_with_stats"]) + sampled_tokens
            bucket["device_us"] = float(bucket["device_us"]) + device_us
            bucket["host_us"] = float(bucket["host_us"]) + host_us
            bucket["idle_before_us"] = float(bucket["idle_before_us"]) + idle_before_us
        elif stats_status == "missing":
            bucket["steps_missing_stats"] = int(bucket["steps_missing_stats"]) + 1
        else:
            bucket["steps_mismatched_stats"] = int(bucket["steps_mismatched_stats"]) + 1

    def record_retired_step(
        self,
        *,
        phase: StepPhase,
        prefill_rows: int,
        decode_rows: int,
        prefill_input_tokens: int,
        decode_input_tokens: int,
        verify_positions: int,
        sampled_tokens: int,
        sched_elapsed_us: int,
        stats_status: StatsStatus,
        device_us: float = 0.0,
        host_us: float = 0.0,
        idle_before_us: float = 0.0,
    ) -> None:
        self.retired_steps += 1
        if stats_status == "ok":
            self.steps_with_stats += 1
        elif stats_status == "missing":
            self.steps_missing_stats += 1
        else:
            self.steps_mismatched_stats += 1

        def _acc(target: dict[str, int | float]) -> None:
            self._accumulate_bucket(
                target,
                prefill_rows=prefill_rows,
                decode_rows=decode_rows,
                prefill_input_tokens=prefill_input_tokens,
                decode_input_tokens=decode_input_tokens,
                verify_positions=verify_positions,
                sampled_tokens=sampled_tokens,
                sched_elapsed_us=sched_elapsed_us,
                stats_status=stats_status,
                device_us=device_us,
                host_us=host_us,
                idle_before_us=idle_before_us,
            )

        _acc(self.step_stats_by_phase[phase])
        eff_tokens = prefill_input_tokens + decode_input_tokens
        if phase == "prefill":
            _acc(self.prefill_by_tokens[token_bucket_of(eff_tokens)])
        elif phase == "mixed":
            _acc(self.mixed_by_tokens[token_bucket_of(eff_tokens)])
        else:
            actual_rows = prefill_rows + decode_rows
            row_bucket = self.decode_step_stats_by_rows.get(actual_rows)
            if row_bucket is None:
                row_bucket = self.decode_step_stats_by_rows[actual_rows] = _new_step_bucket()
            _acc(row_bucket)

    def backfill_delayed_step_stats(
        self,
        *,
        phase: StepPhase,
        actual_rows: int,
        effective_input_tokens: int,
        sampled_tokens: int,
        device_us: float,
        host_us: float,
        idle_before_us: float,
    ) -> None:
        """Promote a retired step whose ``StepStats`` arrived one record late from ``missing`` to ``ok``."""
        self.steps_missing_stats = max(0, self.steps_missing_stats - 1)
        self.steps_with_stats += 1

        def _promote(bucket: dict[str, int | float]) -> None:
            bucket["steps_missing_stats"] = max(0, int(bucket["steps_missing_stats"]) - 1)
            bucket["steps_with_stats"] = int(bucket["steps_with_stats"]) + 1
            bucket["actual_rows_with_stats"] = int(bucket["actual_rows_with_stats"]) + actual_rows
            bucket["effective_input_tokens_with_stats"] = (
                int(bucket["effective_input_tokens_with_stats"]) + effective_input_tokens
            )
            bucket["sampled_tokens_with_stats"] = int(bucket["sampled_tokens_with_stats"]) + sampled_tokens
            bucket["device_us"] = float(bucket["device_us"]) + device_us
            bucket["host_us"] = float(bucket["host_us"]) + host_us
            bucket["idle_before_us"] = float(bucket["idle_before_us"]) + idle_before_us

        _promote(self.step_stats_by_phase[phase])
        if phase == "prefill":
            _promote(self.prefill_by_tokens[token_bucket_of(effective_input_tokens)])
        elif phase == "mixed":
            _promote(self.mixed_by_tokens[token_bucket_of(effective_input_tokens)])
        else:
            row_bucket = self.decode_step_stats_by_rows.get(actual_rows)
            if row_bucket is not None:
                _promote(row_bucket)

    def sample(self, scheduler: Scheduler) -> None:
        now = time.monotonic()
        if now < self.next_sample:
            return
        self.next_sample = now + self.interval_s
        sampled_ns = time.time_ns()
        self.sequence = max(self.sequence + 1, sampled_ns // 1000)
        valid = scheduler.fault is None and not scheduler.held and not scheduler.settings.asleep and all(
            ledger.ready for ledger in scheduler.ledgers)
        data: dict[str, object] = {
            "rsinfer_scheduler_stats_version": 1,
            "scheduler_stats_engine_index": 0,
            "scheduler_stats_valid": int(valid),
            "prefill_remaining_tokens_valid": int(valid),
            "scheduler_stats_sample_time_ms": sampled_ns // 1_000_000,
            "scheduler_stats_sequence": self.sequence,
        }
        if valid:
            data["decode_by_rows"] = self.decode_by_rows
            data["step_stats_semantics"] = dict(STEP_STATS_SEMANTICS)
            data["step_stats_totals"] = {
                "retired_steps": self.retired_steps,
                "steps_with_stats": self.steps_with_stats,
                "steps_missing_stats": self.steps_missing_stats,
                "steps_mismatched_stats": self.steps_mismatched_stats,
            }
            data["step_stats_by_phase"] = {p: _serialize_bucket(self.step_stats_by_phase[p]) for p in PHASES}
            data["prefill_by_tokens"] = {b: _serialize_bucket(self.prefill_by_tokens[b]) for b in TOKEN_BUCKETS}
            data["mixed_by_tokens"] = {b: _serialize_bucket(self.mixed_by_tokens[b]) for b in TOKEN_BUCKETS}
            data["decode_step_stats_by_rows"] = {
                rows: _serialize_bucket(bucket) for rows, bucket in sorted(self.decode_step_stats_by_rows.items())
            }
            data["waiting_scan_stats"] = {
                "view_calls": self.view_calls,
                "waiting_seen_total": self.waiting_seen_total,
                "route_match_calls": self.route_match_calls,
                "prepare_waiting_calls": self.prepare_waiting_calls,
                "view_us_total": round(self.view_us_total, 3),
            }
            data["scheduler_instance_id"] = self.instance_id
            # computed advances on retirement and includes the prefix verified at admission;
            # waiting requests subtract their HBM/CPU cached prefix so prefill_remaining_tokens
            # reflects actual uncached work instead of full prompt length.
            active_prefill: list[tuple[Any, int]] = []
            num_running = 0
            num_waiting = 0
            for entry in scheduler.table.entries():
                if entry.finished():
                    continue
                if getattr(entry, "row", None) is not None:
                    num_running += 1
                else:
                    num_waiting += 1
                rem = _remaining_prefill_tokens(scheduler, entry)
                if rem > 0:
                    active_prefill.append((entry, rem))
            data["num_running"] = num_running
            data["num_waiting"] = num_waiting
            data["prefill_remaining_tokens"] = sum(rem for _, rem in active_prefill)
            req_ids: list[str] = []
            req_id_map: dict[str, str] = {}
            for entry, _ in active_prefill:
                ext = getattr(entry.input, "external_id", "")
                if isinstance(ext, str) and ext and ext not in req_id_map:
                    req_ids.append(ext)
                    req_id_map[ext] = ext
            data["prefill_remaining_req_ids"] = req_ids
            data["request_id_map"] = req_id_map
            data["rsinfer_admitted_prefix_tokens_total"] = self.admitted_prefix_tokens
            data["rsinfer_admitted_prompt_tokens_total"] = self.admitted_prompt_tokens
            data["rsinfer_hbm_prefix_tokens_total"] = self.hbm_prefix_tokens
            data["rsinfer_external_prefix_tokens_total"] = self.external_prefix_tokens
            data["rsinfer_prefix_cache_enabled"] = int(self.prefix_cache)
            data["prefill_uncached_tokens_total"] = self.prefill_tokens_total
            data["prefill_steps_total"] = self.prefill_steps_total
            data["prefill_elapsed_us_total"] = self.prefill_elapsed_us_total
            data["decode_tokens_total"] = self.decode_tokens_total
            data["decode_steps_total"] = self.decode_steps_total
            data["decode_elapsed_us_total"] = self.decode_elapsed_us_total
            data["spec_num_verify_steps_total"] = self.spec_verify_steps_total
            data["spec_num_proposed_tokens_total"] = self.spec_proposed_tokens_total
            data["spec_num_accepted_tokens_total"] = self.spec_accepted_tokens_total
            pd_role_fn = getattr(scheduler, "pd_role", None)
            data["pd_role"] = str(pd_role_fn()) if callable(pd_role_fn) else "none"
            pending_exp = getattr(scheduler, "_pending_exports", None)
            data["pd_pending_exports"] = len(pending_exp) if pending_exp is not None else 0
            retired_exp = getattr(scheduler, "_retired_exports", None)
            data["pd_retired_exports"] = len(retired_exp) if retired_exp is not None else 0
            cache_totals: dict[str, int] = {}
            for ledger in scheduler.ledgers:
                stats = getattr(ledger, "cache_stats", None)
                if stats is not None:
                    for key, value in stats().items():
                        cache_totals[key] = cache_totals.get(key, 0) + int(value)
            data.update(cache_totals)
            capacities = [ledger.kv_token_capacity() for ledger in scheduler.ledgers]
            if all(capacity is not None for capacity in capacities):
                data["num_total_token_capacity"] = sum(cap[0] for cap in capacities if cap is not None)
                data["num_free_token_capacity"] = sum(cap[1] for cap in capacities if cap is not None)
            gdn_fns: list[Any] = [getattr(ledger, "gdn_slot_capacity", None) for ledger in scheduler.ledgers]
            if all(fn is not None for fn in gdn_fns):
                gdn_caps: list[tuple[int, int] | None] = [fn() for fn in gdn_fns]
                if all(cap is not None for cap in gdn_caps):
                    data["num_total_gdn_slots"] = sum(cap[0] for cap in gdn_caps if cap is not None)
                    data["num_free_gdn_slots"] = sum(cap[1] for cap in gdn_caps if cap is not None)
            self._maybe_log_metrics(now, data)
        try:
            self.tmp.write_text(json.dumps(data, separators=(",", ":")))
            self.tmp.replace(self.path)
            self.reported_error = False
        except OSError as exc:
            if not self.reported_error:
                logging.getLogger(__name__).warning("Could not publish scheduler feedback: %s", exc)
                self.reported_error = True
