"""Unit & dependency-closure tests for retired ``StepStats`` aggregation in ``core.sched``."""

from __future__ import annotations

from collections.abc import Collection
import hashlib
import json
from pathlib import Path
from typing import Any

import msgspec
import pytest

from core.change.state import IdentityManifest
from core.change.types import ChangeMeta, ChangeSet
from core.common.framework import FrameworkModules
from core.common.ids import HostId, Identity, ProcId, UnitId
from core.contracts.records import STEP_RESULT, Resync, Sampled, StepStats
from core.deps.planner import World, plan
from core.ipc.records import RecordBuilder, encode_record
from core.sched.feedback import diff_step_stats_samples
from core.sourcetree import read_tree
from core.supervisor.protocol import ProcIntrospection, UnitBrief
from core.supervisor.topology import HostSpec, Mesh, RankPlacement, RoleSpec, Topology
from tests.units.scheduler.support import bed, request
from unit.runtime.types import InstanceState


def _install_worker_stats_hook(
    fx: Any,
    *,
    stats_for_epoch: dict[int, StepStats | None],
    duplicate_epochs: Collection[int] = (),
    wrong_rank_epochs: Collection[int] = (),
    resync_with_stats_epochs: Collection[int] = (),
) -> None:
    """Wrap FixtureWorker._answer so selected epochs carry real StepStats, duplicates, or anomalies."""

    def custom_answer(epoch: int, section: str, value: msgspec.Struct, due: float | None = None) -> None:
        if due is None:
            due = fx.clock() + fx.delay_s + fx.slow.pop(epoch, 0.0)
        if epoch in resync_with_stats_epochs and section == Resync.SECTION:
            rb = (
                RecordBuilder(STEP_RESULT, epoch, fx.rank)
                .add(section, value)
                .add(StepStats.SECTION, StepStats(step=epoch, host_us=99.0, device_us=9999.0, idle_before_us=9.0))
            )
            fx.due.append((due, epoch, encode_record(rb.build())))
            return

        rb = RecordBuilder(STEP_RESULT, epoch, fx.rank).add(section, value)
        if section == Sampled.SECTION and epoch in stats_for_epoch and stats_for_epoch[epoch] is not None:
            st = stats_for_epoch[epoch]
            assert st is not None
            rb.add(StepStats.SECTION, st)
        raw = encode_record(rb.build())

        if epoch in wrong_rank_epochs:
            bad_rb = RecordBuilder(STEP_RESULT, epoch, fx.rank + 1).add(section, value)
            if section == Sampled.SECTION:
                bad_rb.add(StepStats.SECTION, StepStats(step=epoch, host_us=88.0, device_us=8888.0, idle_before_us=8.0))
            fx.due.append((due, epoch, encode_record(bad_rb.build())))

        fx.due.append((due, epoch, raw))

        if epoch in duplicate_epochs and section == Sampled.SECTION:
            dup_rb = (
                RecordBuilder(STEP_RESULT, epoch, fx.rank)
                .add(section, value)
                .add(StepStats.SECTION, StepStats(step=epoch, host_us=777.0, device_us=77777.0, idle_before_us=77.0))
            )
            fx.due.append((due, epoch, encode_record(dup_rb.build())))

    setattr(fx, "_answer", custom_answer)


def test_step_stats_duplicate_resync_missing_mismatched_and_window_delta(tmp_path: Path) -> None:
    feedback_dir = tmp_path / "fb"
    feedback_dir.mkdir()
    path = feedback_dir / "engine-0.json"
    config = {"sched.feedback_path": str(path), "sched.feedback_interval_ms": 1}

    with bed(ranks=1, max_batch=4, token_budget=8, delay_s=0.002, config=config) as b:
        fx = b.workers[0].fixture
        # Script epoch 2 to Resync (even if a buggy sender attaches StepStats, Resync must NOT count!)
        fx.script[2] = "resync"
        stats_map: dict[int, StepStats | None] = {
            # Epoch 1: prefill chunk 1 (8 tokens) -> valid StepStats + duplicate reply + wrong-rank reply
            1: StepStats(step=1, host_us=40.5, device_us=1200.25, idle_before_us=15.0),
            # Epoch 2: scripted Resync -> followed by Epoch 3 re-running chunk 2 (4 tokens) with missing StepStats (None)
            3: None,
            # Epoch 4: decode step 1 -> mismatched StepStats (step=999 != epoch 4)
            4: StepStats(step=999, host_us=25.0, device_us=300.0, idle_before_us=5.0),
            # Epoch 5: decode step 2 -> valid StepStats
            5: StepStats(step=5, host_us=20.0, device_us=250.5, idle_before_us=4.25),
        }
        _install_worker_stats_hook(
            fx,
            stats_for_epoch=stats_map,
            duplicate_epochs={1},
            wrong_rank_epochs={1},
            resync_with_stats_epochs={2},
        )

        # Window 1: 12-token prompt (8 + 4 prefill chunks) + 3 output tokens (1 from prefill end + 2 decodes)
        b.client.send([request(1, list(range(1, 13)), 3)])
        b.run_until(
            lambda: (
                b.finished(1)()
                and b.idle()
                and path.exists()
                and json.loads(path.read_text()).get("step_stats_totals", {}).get("retired_steps") == 4
            )
        )
        snap_w1 = json.loads(path.read_text())

        totals1 = snap_w1["step_stats_totals"]
        # Executed & retired steps: epoch 1 (prefill 8 tok, ok), epoch 3 (prefill 4 tok, missing),
        # epoch 4 (decode 1 row, mismatched), epoch 5 (decode 1 row, ok). Epoch 2 (Resync) NOT counted!
        assert totals1 == {
            "retired_steps": 4,
            "steps_with_stats": 2,
            "steps_missing_stats": 1,
            "steps_mismatched_stats": 1,
        }
        pref1 = snap_w1["step_stats_by_phase"]["prefill"]
        assert pref1["steps"] == 2
        assert pref1["steps_with_stats"] == 1
        assert pref1["steps_missing_stats"] == 1
        assert pref1["effective_input_tokens"] == 12
        assert pref1["effective_input_tokens_with_stats"] == 8
        assert pref1["device_us"] == pytest.approx(1200.25)
        assert pref1["host_us"] == pytest.approx(40.5)
        assert pref1["idle_before_us"] == pytest.approx(15.0)

        dec1 = snap_w1["step_stats_by_phase"]["decode"]
        assert dec1["steps"] == 2
        assert dec1["steps_with_stats"] == 1
        assert dec1["steps_mismatched_stats"] == 1
        assert dec1["actual_rows_total"] == 2 and dec1["actual_rows_with_stats"] == 1
        assert dec1["effective_input_tokens"] == 2 and dec1["effective_input_tokens_with_stats"] == 1
        assert dec1["device_us"] == pytest.approx(250.5)
        assert dec1["host_us"] == pytest.approx(20.0)
        assert dec1["idle_before_us"] == pytest.approx(4.25)

        # Window 2: exercise mixed phase (1 decoding row + 1 prefill row in the same step!) and diff_step_stats_samples
        for ep in range(6, 20):
            stats_map[ep] = StepStats(step=ep, host_us=30.0, device_us=500.0, idle_before_us=6.0)

        # Start request 2 (4 prompt tokens, 6 max_tokens), wait until it enters decode, then send request 3 (4 prompt tokens, 1 max_token)
        b.client.send([request(2, [1, 2, 3, 4], 6)])
        b.run_until(lambda: len(b.client.outputs[2].tokens) >= 1)
        b.client.send([request(3, [5, 6, 7, 8], 1)])
        b.run_until(
            lambda: (
                b.finished(2, 3)()
                and b.idle()
                and json.loads(path.read_text()).get("step_stats_totals", {}).get("retired_steps", 0) >= 10
                and json.loads(path.read_text())["scheduler_stats_sequence"] > snap_w1["scheduler_stats_sequence"]
            )
        )
        snap_w2 = json.loads(path.read_text())

        delta = diff_step_stats_samples(snap_w1, snap_w2)
        assert delta["step_stats_totals"]["steps_missing_stats"] == 0
        assert delta["step_stats_totals"]["steps_mismatched_stats"] == 0
        assert delta["step_stats_totals"]["retired_steps"] == delta["step_stats_totals"]["steps_with_stats"]
        # Verify mixed phase is accounted separately from pure prefill and pure decode:
        mixed_delta = delta["step_stats_by_phase"]["mixed"]
        if mixed_delta["steps"] > 0:
            assert mixed_delta["prefill_rows_total"] >= 1 and mixed_delta["decode_rows_total"] >= 1
            assert mixed_delta["effective_input_tokens"] == (
                mixed_delta["prefill_input_tokens"] + mixed_delta["decode_input_tokens"]
            )
            assert mixed_delta["device_us"] == pytest.approx(500.0 * mixed_delta["steps"])


def test_direct_mixed_step_and_speculative_verify_accounting(tmp_path: Path) -> None:
    """Directly verify mixed-step vs pure-prefill vs speculative-decode token & row definitions
    and cross-instance diff guard."""
    from core.sched.feedback import FeedbackWriter

    p1 = tmp_path / "f1.json"
    fb = FeedbackWriter(str(p1), interval_ms=1, prefix_cache=True)
    # 1) Pure prefill of 4096 tokens across 2 rows:
    fb.record_retired_step(
        phase="prefill",
        prefill_rows=2,
        decode_rows=0,
        prefill_input_tokens=4096,
        decode_input_tokens=0,
        verify_positions=0,
        sampled_tokens=1,
        sched_elapsed_us=19000,
        stats_status="ok",
        device_us=18250.5,
        host_us=120.25,
        idle_before_us=12.0,
    )
    # 2) Mixed step: 1 prefill row (1024 tokens) + 3 decode rows (3 input tokens) = 4 actual rows, 1027 effective input tokens
    fb.record_retired_step(
        phase="mixed",
        prefill_rows=1,
        decode_rows=3,
        prefill_input_tokens=1024,
        decode_input_tokens=3,
        verify_positions=3,
        sampled_tokens=4,
        sched_elapsed_us=9200,
        stats_status="ok",
        device_us=8800.0,
        host_us=95.0,
        idle_before_us=8.5,
    )
    # 3) Speculative decode (EAGLE 5/1/6 -> draft_tokens=6): 4 decode rows -> 4 input tokens, 24 verify positions, 18 sampled tokens
    fb.record_retired_step(
        phase="decode",
        prefill_rows=0,
        decode_rows=4,
        prefill_input_tokens=0,
        decode_input_tokens=4,
        verify_positions=24,
        sampled_tokens=18,
        sched_elapsed_us=17000,
        stats_status="ok",
        device_us=16790.125,
        host_us=85.5,
        idle_before_us=10.25,
    )

    assert fb.prefill_by_tokens["2048_8191"]["effective_input_tokens"] == 4096
    assert fb.prefill_by_tokens["2048_8191"]["actual_rows_total"] == 2
    assert fb.mixed_by_tokens["512_2047"]["effective_input_tokens"] == 1027
    assert fb.mixed_by_tokens["512_2047"]["actual_rows_total"] == 4
    assert fb.mixed_by_tokens["512_2047"]["prefill_rows_total"] == 1
    assert fb.mixed_by_tokens["512_2047"]["decode_rows_total"] == 3
    assert fb.decode_step_stats_by_rows[4]["effective_input_tokens"] == 4
    assert fb.decode_step_stats_by_rows[4]["verify_positions"] == 24
    assert fb.decode_step_stats_by_rows[4]["sampled_tokens"] == 18
    assert fb.decode_step_stats_by_rows[4]["device_us"] == pytest.approx(16790.125)
    assert fb.decode_step_stats_by_rows[4]["host_us"] == pytest.approx(85.5)
    assert fb.decode_step_stats_by_rows[4]["idle_before_us"] == pytest.approx(10.25)

    with pytest.raises(ValueError, match="scheduler_instance_id"):
        diff_step_stats_samples(
            {"scheduler_stats_valid": 1, "scheduler_instance_id": "a", "scheduler_stats_sequence": 1, "scheduler_stats_sample_time_ms": 10},
            {"scheduler_stats_valid": 1, "scheduler_instance_id": "b", "scheduler_stats_sequence": 2, "scheduler_stats_sample_time_ms": 20},
        )


def test_planner_reloads_only_core_sched() -> None:
    """Verify via real ``core.deps.planner.plan`` that changing ``core/sched/{feedback,loop}.py``
    reloads ONLY ``core.sched`` (zero process restarts, zero worker/CUDA-Graph/model/state reloads)."""
    repo_root = Path(__file__).resolve().parents[3]
    framework = FrameworkModules.load(repo_root / "engine")
    tree = read_tree(repo_root / "engine")
    assert not tree.errors

    topo = Topology(
        hosts=[HostSpec(HostId("host-a"), "127.0.0.1", "/tmp/snaps", gpus=[0])],
        mesh=Mesh({"tp": 1}),
        placement=[RankPlacement(0, HostId("host-a"), 0)],
        roles=[
            RoleSpec("frontend", units=[], hosts=[HostId("host-a")]),
            RoleSpec("sched", units=[], hosts=[HostId("host-a")], leads_epochs=True),
            RoleSpec("worker", units=[], per_rank=True, platform="torch_eager"),
        ],
    )

    changed_rel = {f"engine/core/sched/{name}" for name in ("feedback.py", "loop.py", "unit.py", "unit.toml")}
    base_files = {
        str(p.relative_to(repo_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((repo_root / "engine").rglob("*")) if p.suffix in {".py", ".toml"}
    }
    assert changed_rel <= set(base_files)
    new_files = {
        **base_files,
        **{p: hashlib.sha256((base_files[p] + ":next").encode()).hexdigest() for p in changed_rel},
    }
    base_manifest = IdentityManifest(files=base_files, config={}, deps={}, artifacts={}, topology=topo)
    new_manifest = IdentityManifest(files=new_files, config={}, deps={}, artifacts={}, topology=topo)
    running = {
        ProcId(HostId("host-a"), role, 0): ProcIntrospection(
            proc=ProcId(HostId("host-a"), role, 0),
            identity=Identity("ec37b278e14616ca"),
            units=[UnitBrief(str(u), InstanceState.ACTIVE) for u in tree.role_units(topo, role)],
        )
        for role in ("frontend", "sched", "worker")
    }
    res = plan(
        World(
            cs=ChangeSet(
                base=Identity("ec37b278e14616ca"),
                files={p: new_files[p] for p in changed_rel},
                meta=ChangeMeta(when_busy="refuse"),
            ),
            base=base_manifest,
            new=new_manifest,
            base_tree=tree,
            new_tree=tree,
            running=running,
            control=None,
            framework=framework,
        )
    )
    ap = res.unwrap()
    assert not ap.restart_engine and not ap.spawn and not ap.stop
    by_role = {pa.proc.role: pa for pa in ap.procs}
    assert by_role["sched"].restart is None and by_role["sched"].reload is not None
    assert [u.id for u in by_role["sched"].reload.units_to_reload] == [UnitId("core.sched")]
    for other_role in ("worker", "frontend"):
        pa_other = by_role[other_role]
        assert pa_other.restart is None and not pa_other.stage and not pa_other.actions
        assert pa_other.reload is not None
        assert pa_other.reload.units_to_reload == []
        assert pa_other.reload.units_to_add == []
        assert pa_other.reload.units_to_remove == []


def test_injected_retire_exception_does_not_record_step_stats(tmp_path: Path) -> None:
    """Counterexample (@codex): if table.retire / ledger.retire raises during _retire, the failed
    step MUST NOT be counted in step_stats_totals, step_stats_by_phase, or decode_by_rows."""
    path = tmp_path / "retire-fail.json"
    config = {"sched.feedback_path": str(path), "sched.feedback_interval_ms": 1}

    with bed(ranks=1, max_batch=4, token_budget=8, delay_s=0.002, config=config) as b:
        fx = b.workers[0].fixture
        _install_worker_stats_hook(
            fx,
            stats_for_epoch={
                1: StepStats(step=1, host_us=35.0, device_us=900.0, idle_before_us=10.0),
                2: StepStats(step=2, host_us=25.0, device_us=350.0, idle_before_us=5.0),
            },
        )
        loop = b.engine.loop
        orig_retire = loop.table.retire
        calls = {"n": 0}

        def failing_on_second_retire(epoch: int, ran: bool = True, advanced: Any = None) -> list[int]:
            calls["n"] += 1
            if epoch == 2:
                raise RuntimeError("injected table.retire failure")
            return orig_retire(epoch, ran=ran, advanced=advanced)

        setattr(loop.table, "retire", failing_on_second_retire)

        b.client.send([request(1, [1, 2, 3, 4], 3)])
        b.run_until(lambda: loop.fault is not None)

        fb = loop.feedback
        assert fb is not None
        # Step 1 retired cleanly; Step 2 raised inside table.retire and MUST NOT be counted!
        assert fb.retired_steps == 1
        assert fb.steps_with_stats == 1
        assert fb.step_stats_by_phase["prefill"]["steps"] == 1
        assert fb.step_stats_by_phase["decode"]["steps"] == 0
        assert fb.decode_by_rows == {}


def test_delayed_one_frame_step_stats_backfills_without_mismatch(tmp_path: Path) -> None:
    """A worker delivering ``StepStats(step=epoch-1)`` one record late (allowed by contract for CUDA events)
    must backfill the prior step's phase/bucket timings rather than counting as mismatched."""
    path = tmp_path / "delayed.json"
    config = {"sched.feedback_path": str(path), "sched.feedback_interval_ms": 1}

    with bed(ranks=1, max_batch=4, token_budget=8, delay_s=0.002, config=config) as b:
        fx = b.workers[0].fixture
        _install_worker_stats_hook(
            fx,
            stats_for_epoch={
                1: None,
                2: StepStats(step=1, host_us=11.0, device_us=500.0, idle_before_us=2.0),
                3: StepStats(step=2, host_us=12.0, device_us=300.0, idle_before_us=3.0),
            },
        )
        # 4 prompt tokens (1 prefill step=1) + 3 output tokens (1 from prefill + 2 decode steps=2,3).
        b.client.send([request(1, [1, 2, 3, 4], 3)])
        b.run_until(lambda: b.finished(1)() and b.idle())
        fb = b.engine.loop.feedback
        assert fb is not None
        assert fb.retired_steps == 3
        assert fb.steps_mismatched_stats == 0
        assert fb.steps_with_stats == 2
        assert fb.steps_missing_stats == 1  # final step 3 has no subsequent record to carry its delayed stats
        assert fb.step_stats_by_phase["prefill"]["steps_with_stats"] == 1
        assert fb.step_stats_by_phase["prefill"]["device_us"] == pytest.approx(500.0)
        assert fb.step_stats_by_phase["decode"]["steps_with_stats"] == 1
        assert fb.step_stats_by_phase["decode"]["device_us"] == pytest.approx(300.0)
