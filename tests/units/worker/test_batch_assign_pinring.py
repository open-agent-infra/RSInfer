"""Unit tests for ``worker.batch`` persistent dual-event H2D upload ring and all-size Triton page assignment.

Covers:
1. 2x2 orthogonal parity across ``(batch.fast_assign_ring={False, True}) x (batch.triton_all_page_assign={False, True})``
   on <64-page short prefills & decode page growth, >=64-page (~2,850 pages / 182K tokens) PD imports,
   empty/non-zero-offset spans, row removal + reuse, ``slots.swa.slots`` (including duplicate-row
   last-write-wins), and ``batch.record()``.
2. Dual-event protection (``copied[slot]`` vs ``consumed[slot]``): when H2D DMA has already passed
   (``copied[0].passed=True``) while the GPU consumer kernel is still blocked (``consumed[0].passed=False``),
   wrapping past ``SLOTS=16`` synchronizes ``consumed[0]`` before reusing ``device[0]``.
3. Non-blocking capacity growth (>64 KiB): oversized page assignments retire in-flight rings into
   ``_retired_rings`` without host stalls or premature buffer release, then reap once idle.
4. Live config toggling (``pa.reload is None``) for both switches, plus drain-failure safety ensuring
   tables and retired rings are never freed if ``synchronize()`` fails.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from core.contracts.columns import Column
from core.contracts.records import AddedRow, RowDelta, StateAssign, StateOps
from core.contracts.sampling import SamplingParams
from platforms.torch_eager import TorchEagerPlatform
from worker.batch.unit import PersistentBatch, _BatchUploadRing

ENGINE = Path(__file__).resolve().parents[3] / "engine"


class _FakeEvent:
    def __init__(
        self,
        *,
        passed: bool = False,
        fail_sync: bool = False,
        fail_record: bool = False,
        fail_query: bool = False,
    ) -> None:
        self.passed = passed
        self.fail_sync = fail_sync
        self.fail_record = fail_record
        self.fail_query = fail_query
        self.syncs = 0
        self.records = 0
        self.last_stream: object = None

    def record(self, stream: object = None) -> None:
        if self.fail_record:
            raise RuntimeError("simulated CUDA event record failure")
        self.records += 1
        self.last_stream = stream

    def query(self) -> bool:
        if self.fail_query:
            raise RuntimeError("simulated CUDA event query failure")
        return self.passed

    def synchronize(self) -> None:
        self.syncs += 1
        if self.fail_sync:
            raise RuntimeError("simulated CUDA event synchronize failure")
        self.passed = True


def _emulate_triton_assign_pages(
    table: torch.Tensor, packet: torch.Tensor, nrows: int, max_pages: int, page_size: int
) -> None:
    """Exact CPU mirror of ``worker.batch.page_assignment._assign`` pointer arithmetic and layout checks."""
    assert packet.dtype in (torch.int32, torch.int64)
    assert packet.ndim == 1 and packet.is_contiguous()
    row_stride = int(table.stride(0))
    flat_table = table.view(-1)
    pkt = [int(x) for x in packet.tolist()]
    for seq in range(nrows):
        row = pkt[seq * 4]
        dest_page = pkt[seq * 4 + 1]
        begin = pkt[seq * 4 + 2]
        count = pkt[seq * 4 + 3]
        assert count <= max_pages
        for i in range(count * page_size):
            page = pkt[4 * nrows + begin + (i // page_size)] + 1
            dst_idx = row * row_stride + dest_page * page_size + i
            flat_table[dst_idx] = page * page_size + (i % page_size)


def test_2x2_ablation_parity_short_prefill_large_pd_import_decode_growth_and_reuse() -> None:
    """All 4 combinations of ``(fast_assign_ring, triton_all_page_assign)`` produce bit-identical
    ``req_to_token``, ``slots.swa.slots``, ``slots.gdn.slots``, ``last_token``, and ``ids()``."""
    snapshots: dict[
        tuple[bool, bool],
        tuple[list[list[int]], list[int], list[int], list[int], dict[int, list[int]], int],
    ] = {}

    for fast_ring in (False, True):
        for triton_all in (False, True):
            platform = TorchEagerPlatform()
            # 196,608 max_context_len with page_size=64 -> 3,072 max_pages per row (192K context scale).
            batch = PersistentBatch(platform, max_rows=8, max_context_len=196_608, page_size=64)
            batch.set_fast_assign_ring(fast_ring)
            batch.set_triton_all_page_assign(triton_all)
            triton_calls: list[tuple[int, int]] = []

            def _wrapped_assign(
                table: torch.Tensor,
                packet: torch.Tensor,
                nrows: int,
                max_pages: int,
                page_size: int,
                calls: list[tuple[int, int]] = triton_calls,
            ) -> None:
                calls.append((nrows, max_pages))
                _emulate_triton_assign_pages(table, packet, nrows, max_pages, page_size)

            batch._assign_pages_fn = _wrapped_assign
            batch._copy_event_factory = lambda: _FakeEvent(passed=True)
            batch._consume_event_factory = lambda: _FakeEvent(passed=False)
            sp = SamplingParams(temperature=0.0, top_k=1)

            # Step 1: <64-page multi-row short prefill (rows 0, 1, 2 with [3, 0, 11] pages = 14 < 64)
            # plus swa.slots (with duplicate row 0 entry to test deterministic last-write-wins) & gdn.slots.
            d1 = RowDelta(
                [AddedRow(0, 100, sp), AddedRow(1, 101, sp), AddedRow(2, 102, sp)],
                Column.of("i32", []),
                full=True,
            )
            kv1 = StateAssign(
                "kv.paged",
                Column.of("i32", [0, 1, 2]),
                Column.of("i32", [0, 3, 3, 14]),
                Column.of("i32", [10, 11, 12, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]),
            )
            swa1 = StateAssign(
                "swa.slots",
                Column.of("i32", [0, 1, 2, 0]),
                Column.of("i32", [0, 1, 2, 3, 4]),
                Column.of("i32", [2, 5, 7, 9]),
            )
            gdn1 = StateAssign(
                "gdn.slots",
                Column.of("i32", [0, 1, 2]),
                Column.of("i32", [0, 1, 2, 3]),
                Column.of("i32", [4, 5, 6]),
            )
            batch.apply(d1, StateOps(assign=[kv1, swa1, gdn1], copy=[], track=[]))
            batch.record([0, 2], torch.tensor([111, 222], dtype=torch.int64))

            # Step 2: Large PD import (>=64 pages: 2,850 pages = 182,400 tokens on row 3)
            # while row 0 appends 1 decode page (<64 in separate step 3).
            pd_pages = [500 + i for i in range(2850)]
            d2 = RowDelta([AddedRow(3, 103, sp)], Column.of("i32", []), full=False)
            kv2 = StateAssign("kv.paged", Column.of("i32", [3]), Column.of("i32", [0, 2850]), Column.of("i32", pd_pages))
            swa2 = StateAssign("swa.slots", Column.of("i32", [3]), Column.of("i32", [0, 1]), Column.of("i32", [14]))
            batch.apply(d2, StateOps(assign=[kv2, swa2], copy=[], track=[]))

            # Step 3: Decode 1-page growth on rows 0 and 2, plus non-zero-start offset slice on row 1.
            kv3 = StateAssign(
                "kv.paged",
                Column.of("i32", [0, 1, 2]),
                Column.of("i32", [1, 2, 4, 5]),
                Column.of("i32", [9999, 41, 42, 43, 44]),
            )
            batch.apply(RowDelta([], Column.of("i32", []), full=False), StateOps(assign=[kv3], copy=[], track=[]))

            # Step 4: Remove row 2 and reuse row 2 for a new request with 2 KV pages and fresh swa.slots.
            d4 = RowDelta([AddedRow(2, 204, sp)], Column.of("i32", [2]), full=False)
            kv4 = StateAssign("kv.paged", Column.of("i32", [2]), Column.of("i32", [0, 2]), Column.of("i32", [88, 89]))
            swa4 = StateAssign("swa.slots", Column.of("i32", [2]), Column.of("i32", [0, 1]), Column.of("i32", [3]))
            batch.apply(d4, StateOps(assign=[kv4, swa4], copy=[], track=[]))
            batch.record([2, 3], torch.tensor([333, 444], dtype=torch.int64))

            # Check Triton dispatch count:
            # triton_all=False -> only Step 2 (>=64 pages) uses _assign_pages_fn (1 call).
            # triton_all=True  -> Steps 1, 2, 3, 4 ALL use _assign_pages_fn (4 calls)!
            expected_triton_calls = 4 if triton_all else 1
            assert len(triton_calls) == expected_triton_calls

            r2t = batch.binding.buffers()["req_to_token"]
            # Extract populated prefixes of rows 0..3 (rows + 1 -> indices 1..4) for exact comparison:
            r2t_Prefixes = [
                r2t[1, : 4 * 64].tolist(),
                r2t[2, : 2 * 64].tolist(),
                r2t[3, : 2 * 64].tolist(),
                r2t[4, : 10 * 64].tolist() + r2t[4, 2845 * 64 : 2850 * 64].tolist(),
            ]
            swa_buf = batch.binding.buffers()["slots.swa.slots"].tolist()
            gdn_buf = batch.binding.buffers()["slots.gdn.slots"].tolist()
            last_tok = batch.binding.buffers()["last_token"].tolist()
            held_kv = {r: list(ids) for r, ids in batch.ids("kv.paged").items()}
            ring_cursor = next(iter(batch._upload_rings.values())).cursor if batch._upload_rings else 0

            if fast_ring:
                assert ring_cursor > 0
            else:
                assert ring_cursor == 0

            snapshots[(fast_ring, triton_all)] = (
                r2t_Prefixes,
                swa_buf,
                gdn_buf,
                last_tok,
                held_kv,
                len(triton_calls),
            )
            batch.free()

    ref = snapshots[(False, False)]
    # Verify duplicate row 0 swa.slots resolved to last entry (9 + 1 == 10):
    assert ref[1][1] == 10
    for arm, snap in snapshots.items():
        assert snap[:5] == ref[:5], f"state mismatch on arm {arm}"


def test_upload_ring_waits_for_blocked_consumer_when_h2d_copy_already_passed() -> None:
    """When ``copied[slot]`` has already passed (host staging free) while ``consumed[slot]`` is
    still blocked (GPU consumer running), wrapping past 16 uploads waits on ``consumed[slot]``."""
    copy_evs: list[_FakeEvent] = []
    cons_evs: list[_FakeEvent] = []

    ring = _BatchUploadRing(
        stream="stream0",
        device=torch.device("cpu"),
        copy_event_factory=lambda: (copy_evs.append(_FakeEvent(passed=False)) or copy_evs[-1]),
        consume_event_factory=lambda: (cons_evs.append(_FakeEvent(passed=False)) or cons_evs[-1]),
    )
    assert len(copy_evs) == _BatchUploadRing.SLOTS == 16
    assert len(cons_evs) == _BatchUploadRing.SLOTS == 16

    dev_ptrs: list[int] = []
    for i in range(16):
        dev_i64, s = ring.upload_i64_1d([100 + i, 200 + i])
        assert s == i
        dev_ptrs.append(dev_i64.data_ptr())
        copy_evs[i].passed = True  # H2D copy finished!
        ring.record_consumed(s)
        assert cons_evs[i].records == 1 and cons_evs[i].passed is False  # Consumer still blocked!

    assert len(set(dev_ptrs)) == 16
    assert all(ev.syncs == 0 for ev in copy_evs)
    assert all(ev.syncs == 0 for ev in cons_evs)

    # 17th upload wraps onto slot 0: must synchronize cons_evs[0] even though copy_evs[0].passed is True!
    wrapped, s_wrap = ring.upload_i64_1d([999])
    assert s_wrap == 0 and wrapped.tolist() == [999]
    assert copy_evs[0].syncs == 0
    assert cons_evs[0].syncs == 1
    assert all(ev.syncs == 0 for ev in cons_evs[1:])


def test_oversized_assign_retires_inflight_ring_without_host_stall_and_reaps_when_idle() -> None:
    """Exceeding the 64 KiB per-slot initial capacity while an earlier upload's consumer is still in
    flight retires the old ring into ``_retired_rings`` without stalling or freeing its buffers,
    then reaps it once idle."""
    platform = TorchEagerPlatform()
    batch = PersistentBatch(platform, max_rows=16, max_context_len=131_072, page_size=4)
    batch.set_fast_assign_ring(True)
    batch.set_triton_all_page_assign(True)
    batch._assign_pages_fn = _emulate_triton_assign_pages

    cons_events: list[_FakeEvent] = []
    batch._copy_event_factory = lambda: _FakeEvent(passed=True)
    batch._consume_event_factory = lambda: (cons_events.append(_FakeEvent(passed=False)) or cons_events[-1])

    sp = SamplingParams(temperature=0.0, top_k=1)
    # Step 1: Small assignment allocates initial 64 KiB ring; consumer event cons_events[0] stays unsettled.
    d1 = RowDelta([AddedRow(r, 10 + r, sp) for r in range(8)], Column.of("i32", []), full=True)
    kv1 = StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 4]), Column.of("i32", [1, 2, 3, 4]))
    batch.apply(d1, StateOps(assign=[kv1], copy=[], track=[]))

    initial_ring = next(iter(batch._upload_rings.values()))
    initial_dev_ptr = initial_ring.device.data_ptr()
    assert initial_ring.slot_bytes == 65536
    assert cons_events[0].syncs == 0 and cons_events[0].passed is False

    # Step 2: Oversized assignment (>64 KiB: 7 rows x 3,000 pages = 21,000 int32s = 84,000+ bytes).
    big_rows = [1, 2, 3, 4, 5, 6, 7]
    big_offsets = [i * 3000 for i in range(8)]
    big_ids = list(range(21_000))
    kv_big = StateAssign(
        "kv.paged",
        Column.of("i32", big_rows),
        Column.of("i32", big_offsets),
        Column.of("i32", big_ids),
    )
    batch.apply(RowDelta([], Column.of("i32", []), full=False), StateOps(assign=[kv_big], copy=[], track=[]))

    # Zero host stall during growth, and initial_ring is retained in _retired_rings with buffers intact!
    assert cons_events[0].syncs == 0
    assert len(batch._retired_rings) == 1
    assert batch._retired_rings[0] is initial_ring
    assert batch._retired_rings[0].device.data_ptr() == initial_dev_ptr
    grown_ring = next(iter(batch._upload_rings.values()))
    assert grown_ring is not initial_ring and grown_ring.slot_bytes >= 84_000

    # Once initial_ring's consumer finishes, the next ring lookup reaps _retired_rings non-blockingly.
    cons_events[0].passed = True
    batch.record([0], torch.tensor([77], dtype=torch.int64))
    assert batch._retired_rings == []
    batch.free()


def test_live_config_switches_and_drain_failure_retains_buffers() -> None:
    """``batch.fast_assign_ring`` and ``batch.triton_all_page_assign`` apply ``false -> true -> false``
    live without reloading ``worker.batch`` (``pa.reload is None``), and a failed ``synchronize()``
    during ``drain_uploads()`` / ``free()`` preserves retired rings and allocated batch tables."""
    from core.change.state import IdentityManifest
    from core.change.types import ChangeSet, ProcActions
    from core.common.framework import FrameworkModules
    from core.common.ids import Identity, UnitId
    from core.common.manifest import ConfigKeyDecl, UnitManifest, UnitSection, load_manifest
    from core.common.result import Ok
    from core.context.config import ConfigEntry
    from core.deps.planner import World, plan
    from core.sourcetree import UnitSource, read_tree
    from core.supervisor import HostSpec, Mesh, RankPlacement, RoleSpec, Topology
    from tests.framework.support import PROC
    from unit.runtime import ProcessPlan, UnitRuntime, UnitSpec
    from unit.runtime.host import introspection
    from unit.runtime.proxy import provider

    batch_manifest = load_manifest(ENGINE / "worker/batch/unit.toml").unwrap()
    page_size_decl = ConfigKeyDecl(type="int", default=4, binding="startup")
    kv_stub_manifest = UnitManifest(
        unit=UnitSection(id=UnitId("state.kv_paged"), kind="state", entry="worker.batch.unit:Unit", process=["worker"]),
        config={"state.kv.page_size": page_size_decl},
    )
    tree = read_tree(ENGINE)
    tree.units[UnitId("state.kv_paged")] = UnitSource(kv_stub_manifest, ENGINE / "worker/batch")

    config = {
        key: ConfigEntry(UnitId("worker.batch"), decl, decl.default)
        for key, decl in batch_manifest.config.items()
    }
    config["state.kv.page_size"] = ConfigEntry(UnitId("state.kv_paged"), page_size_decl, 4)

    rt = UnitRuntime(PROC, platform=TorchEagerPlatform(cuda=False))
    rt.load_process_plan(
        ProcessPlan(PROC, Identity("b"), [UnitSpec(batch_manifest)], config=config)
    ).unwrap()

    def _plan_change(key: str, value: Any) -> ProcActions:
        intro = introspection(rt, PROC, Identity("b"))
        topo = Topology(
            [HostSpec(PROC.host, "addr", "/snapshots", gpus=[0])],
            Mesh({"tp": 1}),
            [RankPlacement(0, PROC.host, 0)],
            [RoleSpec("worker", [UnitId("worker.batch")], per_rank=True)],
        )
        cfg = {**intro.config, key: value}
        res = plan(
            World(
                ChangeSet(base=Identity("b"), config=cfg),
                IdentityManifest(topology=topo),
                IdentityManifest(config=cfg, topology=topo),
                tree,
                tree,
                {PROC: intro},
                None,
                FrameworkModules.default(),
            )
        )
        assert isinstance(res, Ok) and not res.value.restart_engine, res
        (pa,) = res.value.procs
        return pa

    try:
        batch_svc = provider(rt.lookup("worker.batch@1"))
        assert isinstance(batch_svc, PersistentBatch)
        gen_before = batch_svc.generation
        for key in ("batch.fast_assign_ring", "batch.triton_all_page_assign"):
            pa_on = _plan_change(key, True)
            assert pa_on.reload is None
            rt.config.set_now(pa_on.config).unwrap()
            assert rt.config.value(key) is True

            pa_off = _plan_change(key, False)
            assert pa_off.reload is None
            rt.config.set_now(pa_off.config).unwrap()
            assert rt.config.value(key) is False
        assert batch_svc.generation == gen_before
        pa_cap = _plan_change("batch.max_retired_ring_bytes", 8 * 1024 * 1024)
        assert pa_cap.reload is None
        rt.config.set_now(pa_cap.config).unwrap()
        assert rt.config.value("batch.max_retired_ring_bytes") == 8 * 1024 * 1024
    finally:
        rt.unload_all().unwrap()

    # Verify drain failure does NOT release retired rings or PersistentBatch tables while GPU may be active:
    platform = TorchEagerPlatform()
    batch = PersistentBatch(platform, max_rows=4, max_context_len=64, page_size=4)
    batch.set_fast_assign_ring(True)
    failing_cons: list[_FakeEvent] = []
    batch._copy_event_factory = lambda: _FakeEvent(passed=True)
    batch._consume_event_factory = lambda: (
        failing_cons.append(_FakeEvent(passed=False, fail_sync=True)) or failing_cons[-1]
    )
    sp = SamplingParams(temperature=0.0, top_k=1)
    batch.apply(
        RowDelta([AddedRow(0, 1, sp)], Column.of("i32", []), full=True),
        StateOps(
            assign=[StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 2]), Column.of("i32", [0, 1]))],
            copy=[],
            track=[],
        ),
    )
    active_ring = next(iter(batch._upload_rings.values()))
    batch._retired_rings.append(active_ring)

    with pytest.raises(RuntimeError, match="simulated CUDA event synchronize failure"):
        batch.free()

    # Failed synchronize() quarantines the ring, disables fast_assign_ring, and retains batch tables!
    assert batch.fast_assign_ring is False and batch._ring_poisoned is True
    assert len(batch.allocated) >= 2 and "req_to_token" in batch.tensors
    assert active_ring in batch._quarantined_rings

    # Subsequent free() continues to refuse releasing batch tables while quarantined ring has unknown completion!
    with pytest.raises(RuntimeError, match="unknown completion state"):
        batch.free()
    assert len(batch.allocated) >= 2 and active_ring in batch._quarantined_rings


@pytest.mark.parametrize("fast_ring", [False, True])
@pytest.mark.parametrize("triton_all", [False, True])
def test_non_i32_integer_columns_match_explicit_expected_page_slots_and_reject_f32_before_mutating_rows(
    fast_ring: bool, triton_all: bool
) -> None:
    """Explicit ground-truth check for ``ids=Column.of('i64', [10, 11])`` and ``Column.of('u8', [5, 6])``
    with ``page_size=64`` (must never reinterpret 8-byte ``i64`` payload as ``[10, 0]`` ``i32``s),
    plus pre-mutation rejection of non-integer ``f32`` ``StateAssign`` columns."""
    platform = TorchEagerPlatform()
    batch = PersistentBatch(platform, max_rows=4, max_context_len=1024, page_size=64)
    batch.set_fast_assign_ring(fast_ring)
    batch.set_triton_all_page_assign(triton_all)
    batch._assign_pages_fn = _emulate_triton_assign_pages
    batch._copy_event_factory = lambda: _FakeEvent(passed=True)
    batch._consume_event_factory = lambda: _FakeEvent(passed=True)

    sp = SamplingParams(temperature=0.0, top_k=1)
    # Regression check: page_size=64, offsets=[0, 2], ids=Column.of("i64", [10, 11]).
    # Page 10 -> (10 + 1) * 64 = 704..767; Page 11 -> (11 + 1) * 64 = 768..831.
    d1 = RowDelta([AddedRow(0, 1, sp), AddedRow(1, 2, sp)], Column.of("i32", []), full=True)
    kv_i64 = StateAssign("kv.paged", Column.of("i64", [0]), Column.of("i64", [0, 2]), Column.of("i64", [10, 11]))
    kv_u8 = StateAssign("kv.paged", Column.of("u8", [1]), Column.of("u8", [0, 2]), Column.of("u8", [5, 6]))
    swa_i64 = StateAssign("swa.slots", Column.of("i64", [0, 1]), Column.of("i64", [0, 1, 2]), Column.of("i64", [3, 7]))
    batch.apply(d1, StateOps(assign=[kv_i64, kv_u8, swa_i64], copy=[], track=[]))

    r2t = batch.binding.buffers()["req_to_token"]
    assert list(batch.ids("kv.paged")[0]) == [10, 11]
    assert [int(r2t[1, 0].item()), int(r2t[1, 64].item())] == [704, 768]
    assert r2t[1, :128].tolist() == list(range(704, 768)) + list(range(768, 832))

    assert list(batch.ids("kv.paged")[1]) == [5, 6]
    assert [int(r2t[2, 0].item()), int(r2t[2, 64].item())] == [384, 448]
    assert r2t[2, :128].tolist() == list(range(384, 448)) + list(range(448, 512))

    swa_buf = batch.binding.buffers()["slots.swa.slots"]
    assert [int(swa_buf[1].item()), int(swa_buf[2].item())] == [4, 8]

    # Non-integer f32 StateAssign must be rejected in _within_limits BEFORE mutating batch.rows!
    bad_assign = StateAssign(
        "kv.paged", Column.of("i32", [2]), Column.of("i32", [0, 1]), Column.of("f32", [1.0])
    )
    with pytest.raises(ValueError, match="requires integer columns"):
        batch.apply(
            RowDelta([AddedRow(2, 99, sp)], Column.of("i32", [0]), full=False),
            StateOps(assign=[bad_assign], copy=[], track=[]),
        )
    # Row 0 was NOT deleted and row 2 was NOT added!
    assert 0 in batch.rows and 2 not in batch.rows
    assert list(batch.ids("kv.paged")[0]) == [10, 11]
    batch.free()


@pytest.mark.parametrize("fail_which", ["copied_record", "consumed_record"])
def test_event_record_failure_after_submitted_copy_or_consumer_quarantines_ring_across_growth_disable_and_free(
    fail_which: str,
) -> None:
    """When ``copy_()`` (or the consumer kernel) has already been submitted onto the stream and
    ``copied.record()`` (or ``consumed.record()``) throws, completion is unknown:
    1. The batch immediately quarantines that ring and permanently disables ``fast_assign_ring``;
    2. Repeated retry attempts (including oversized >64 KiB assignments with ``fail_record=True``
       still armed!) NEVER allocate another ring or grow ``quarantined_ring_bytes``;
    3. Re-enabling ``set_fast_assign_ring(True)`` (or calling ``_ring_for``) is rejected;
    4. ``free()`` refuses to release ``batch.allocated`` tables or the quarantined ring."""
    platform = TorchEagerPlatform()
    batch = PersistentBatch(platform, max_rows=8, max_context_len=131_072, page_size=4)
    batch.set_fast_assign_ring(True)
    batch.set_triton_all_page_assign(True)
    batch._assign_pages_fn = _emulate_triton_assign_pages

    # Keep fail_record=True permanently armed on slot 0 to prove repeated retries never create new rings!
    copy_created = 0
    cons_created = 0

    def _mk_copy() -> _FakeEvent:
        nonlocal copy_created
        copy_created += 1
        return _FakeEvent(passed=False, fail_record=(fail_which == "copied_record"))

    def _mk_cons() -> _FakeEvent:
        nonlocal cons_created
        cons_created += 1
        return _FakeEvent(passed=False, fail_record=(fail_which == "consumed_record"))

    batch._copy_event_factory = _mk_copy
    batch._consume_event_factory = _mk_cons

    sp = SamplingParams(temperature=0.0, top_k=1)
    with pytest.raises(RuntimeError, match="simulated CUDA event record failure"):
        batch.apply(
            RowDelta([AddedRow(0, 1, sp)], Column.of("i32", []), full=True),
            StateOps(
                assign=[StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 2]), Column.of("i32", [3, 4]))],
                copy=[],
                track=[],
            ),
        )

    # Immediately poisoned & quarantined after first unknown completion state:
    assert batch.fast_assign_ring is False
    assert batch._ring_poisoned is True
    assert batch._upload_rings == {}
    assert len(batch._quarantined_rings) == 1
    tainted_ring = batch._quarantined_rings[0]
    tainted_host_ptr = tainted_ring.host.data_ptr()
    tainted_dev_ptr = tainted_ring.device.data_ptr()
    assert tainted_ring.has_unknown_completion() is True
    assert tainted_ring.is_idle() is False
    st0 = batch.assign_stats()
    assert st0["active_ring_count"] == 0 and st0["active_ring_bytes"] == 0
    assert st0["retired_ring_count"] == 0 and st0["retired_ring_bytes"] == 0
    assert st0["quarantined_ring_count"] == 1
    assert st0["quarantined_ring_bytes"] == tainted_ring.ring_bytes == 1024 * 1024
    assert copy_created == 16 and cons_created == 16

    # 1) Hot re-enable (set_fast_assign_ring(True)) and direct _ring_for() MUST both be rejected!
    with pytest.raises(RuntimeError, match="quarantined with unknown completion state"):
        batch.set_fast_assign_ring(True)
    assert batch.fast_assign_ring is False
    with pytest.raises(RuntimeError, match="disabled due to quarantined unknown completion state"):
        batch._ring_for(torch.device("cpu"), 64)

    # 2) Run 4 consecutive retry steps (including oversized >64 KiB assignments and record()):
    # ring stays disabled, ZERO new rings or events are created, quarantined_ring_bytes NEVER grows,
    # and tainted_ring's buffers remain alive!
    for retry_i in range(4):
        big_ids = list(range(retry_i * 10, retry_i * 10 + 20_000))
        batch.apply(
            RowDelta([AddedRow(r, 100 * (retry_i + 1) + r, sp) for r in range(8)], Column.of("i32", []), full=True),
            StateOps(
                assign=[
                    StateAssign(
                        "kv.paged",
                        Column.of("i32", list(range(8))),
                        Column.of("i32", [i * 2500 for i in range(9)]),
                        Column.of("i32", big_ids),
                    ),
                    StateAssign(
                        "swa.slots",
                        Column.of("i32", [0, 1]),
                        Column.of("i32", [0, 1, 2]),
                        Column.of("i32", [retry_i, retry_i + 1]),
                    ),
                ],
                copy=[],
                track=[],
            ),
        )
        batch.record([0, 1], torch.tensor([11 + retry_i, 22 + retry_i], dtype=torch.int64))

    st_after = batch.assign_stats()
    assert copy_created == 16 and cons_created == 16  # Zero additional rings allocated!
    assert st_after["active_ring_count"] == 0 and st_after["active_ring_bytes"] == 0
    assert st_after["retired_ring_count"] == 0 and st_after["retired_ring_bytes"] == 0
    assert st_after["quarantined_ring_count"] == 1
    assert st_after["quarantined_ring_bytes"] == 1024 * 1024
    assert st_after["peak_quarantined_ring_bytes"] == 1024 * 1024
    assert st_after["peak_total_ring_bytes"] == 1024 * 1024
    assert batch._quarantined_rings == [tainted_ring]
    assert tainted_ring.host.data_ptr() == tainted_host_ptr
    assert tainted_ring.device.data_ptr() == tainted_dev_ptr

    # 3) drain_uploads() and free() refuse to release batch.allocated tables or tainted_ring!
    with pytest.raises(RuntimeError, match="unknown completion state"):
        batch.drain_uploads()
    with pytest.raises(RuntimeError, match="unknown completion state"):
        batch.free()
    assert len(batch.allocated) >= 2 and "req_to_token" in batch.tensors
    assert tainted_ring in batch._quarantined_rings


def test_consecutive_ring_growth_with_blocked_consumers_enforces_max_retired_bytes_and_tracks_assign_stats() -> None:
    """Consecutive capacity expansions while old consumer events stay blocked separately report
    ``active_ring_bytes``, ``retired_ring_bytes`` (``peak_retired_ring_bytes``), ``quarantined_ring_bytes``,
    and ``peak_total_ring_bytes`` (capturing active + retired expansion overlap), while enforcing
    ``max_retired_bytes`` via oldest-first FIFO ``drain()``."""
    platform = TorchEagerPlatform()
    batch = PersistentBatch(platform, max_rows=32, max_context_len=262_144, page_size=4)
    batch.set_fast_assign_ring(True)
    batch.set_triton_all_page_assign(True)
    # Cap retired budget at 3.0 MiB (= 3,145,728 bytes per side).
    batch.set_max_retired_bytes(3 * 1024 * 1024)
    batch._assign_pages_fn = _emulate_triton_assign_pages

    all_cons_events: list[_FakeEvent] = []
    batch._copy_event_factory = lambda: _FakeEvent(passed=True)
    batch._consume_event_factory = lambda: (all_cons_events.append(_FakeEvent(passed=False)) or all_cons_events[-1])

    sp = SamplingParams(temperature=0.0, top_k=1)
    # Step 1: Admit 16 rows + mount 4 pages (<64) + swa.slots -> allocates Ring 0 (64 KiB/slot = 1.0 MiB total).
    d_init = RowDelta([AddedRow(r, 100 + r, sp) for r in range(16)], Column.of("i32", []), full=True)
    kv_lt64 = StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 4]), Column.of("i32", [0, 1, 2, 3]))
    swa_init = StateAssign("swa.slots", Column.of("i32", [0]), Column.of("i32", [0, 1]), Column.of("i32", [0]))
    batch.apply(d_init, StateOps(assign=[kv_lt64, swa_init], copy=[], track=[]))
    st1 = batch.assign_stats()
    assert st1["kv_assign_calls_lt64"] == 1 and st1["kv_assign_calls_ge64"] == 0
    assert st1["kv_last_step_pages"] == 4 and st1["slot_assign_calls"] == 1
    ring0 = next(iter(batch._upload_rings.values()))
    assert ring0.ring_bytes == 1024 * 1024  # 1.0 MiB
    assert st1["active_ring_bytes"] == 1024 * 1024 and st1["retired_ring_bytes"] == 0

    # Reuse-only step (no new StateAssign): kv_last_step_pages resets to 0!
    batch.apply(RowDelta([], Column.of("i32", []), full=False), StateOps(assign=[], copy=[], track=[]))
    assert batch.assign_stats()["kv_last_step_pages"] == 0

    # Growth #1: ~96 KiB/slot (24,000 int32s -> Ring 1 ~ 1.5 MiB). Retired = Ring 0 (1.0 MiB <= 3.0 MiB) -> 0 waits!
    kv_g1 = StateAssign(
        "kv.paged",
        Column.of("i32", [1, 2, 3, 4]),
        Column.of("i32", [0, 6000, 12000, 18000, 24000]),
        Column.of("i32", list(range(24_000))),
    )
    batch.apply(RowDelta([], Column.of("i32", []), full=False), StateOps(assign=[kv_g1], copy=[], track=[]))
    ring1 = next(iter(batch._upload_rings.values()))
    st_g1 = batch.assign_stats()
    assert st_g1["retired_budget_waits"] == 0
    assert st_g1["retired_ring_count"] == 1
    assert st_g1["retired_ring_bytes"] == ring0.ring_bytes
    assert st_g1["active_ring_bytes"] == ring1.ring_bytes

    # Growth #2: ~160 KiB/slot (40,000 int32s -> Ring 2 ~ 2.5 MiB).
    # Retired = Ring 0 (1.0 MiB) + Ring 1 (~1.5 MiB) = ~2.5 MiB <= 3.0 MiB -> 0 waits!
    kv_g2 = StateAssign(
        "kv.paged",
        Column.of("i32", [5, 6, 7, 8]),
        Column.of("i32", [0, 10000, 20000, 30000, 40000]),
        Column.of("i32", list(range(40_000))),
    )
    batch.apply(RowDelta([], Column.of("i32", []), full=False), StateOps(assign=[kv_g2], copy=[], track=[]))
    ring2 = next(iter(batch._upload_rings.values()))
    st_g2 = batch.assign_stats()
    expected_two_rings = ring0.ring_bytes + ring1.ring_bytes
    assert expected_two_rings <= 3 * 1024 * 1024
    assert st_g2["retired_budget_waits"] == 0
    assert st_g2["retired_ring_count"] == 2
    assert st_g2["retired_ring_bytes"] == expected_two_rings
    assert st_g2["peak_retired_ring_bytes"] == expected_two_rings
    assert st_g2["active_ring_bytes"] == ring2.ring_bytes
    assert st_g2["peak_total_ring_bytes"] == expected_two_rings + ring2.ring_bytes

    # Growth #3: ~256 KiB/slot (64,000 int32s -> Ring 3 ~ 4.0 MiB).
    # Adding Ring 2 (~2.5 MiB) would exceed 3.0 MiB -> drains Ring 0 AND Ring 1 in FIFO order first!
    kv_g3 = StateAssign(
        "kv.paged",
        Column.of("i32", [9, 10, 11, 12]),
        Column.of("i32", [0, 16000, 32000, 48000, 64000]),
        Column.of("i32", list(range(64_000))),
    )
    batch.apply(RowDelta([], Column.of("i32", []), full=False), StateOps(assign=[kv_g3], copy=[], track=[]))
    ring3 = next(iter(batch._upload_rings.values()))
    st_g3 = batch.assign_stats()
    # Both Ring 0 and Ring 1 had their in-flight consumer events synchronized BEFORE eviction!
    assert ring0.is_idle() is True and ring1.is_idle() is True
    assert ring2.is_idle() is False  # Ring 2 consumer was NOT stalled!
    assert st_g3["retired_budget_waits"] == 2
    assert st_g3["retired_ring_count"] == 1 and batch._retired_rings == [ring2]
    assert st_g3["retired_ring_bytes"] == ring2.ring_bytes <= 3 * 1024 * 1024
    assert st_g3["peak_retired_ring_bytes"] <= 3 * 1024 * 1024
    assert st_g3["quarantined_ring_bytes"] == 0
    assert st_g3["active_ring_bytes"] == ring3.ring_bytes
    # Total peak explicitly reflects active + retired overlap (ring2 + ring3 > max_retired_bytes):
    assert st_g3["peak_total_ring_bytes"] == ring2.ring_bytes + ring3.ring_bytes
    assert st_g3["kv_assign_calls_lt64"] == 1 and st_g3["kv_assign_calls_ge64"] == 3
    assert st_g3["kv_triton_calls"] == 4 and st_g3["kv_fallback_calls"] == 0
    batch.free()


def test_ring_growth_sync_or_query_failure_preserves_strong_references_on_current_and_retired_rings() -> None:
    """Covers ring ownership edge cases during ``_ring_for()`` capacity expansion:
    1. Replacing current active ring with ``max_retired_bytes = 0`` when ``ring.drain()`` throws
       ``synchronize()`` error (or ``is_idle()`` throws ``query()`` error): ``ring`` is never
       dropped from ``_upload_rings`` before quarantine, upload ring is disabled, and ``free()``
       retains ``batch.allocated`` tables.
    2. Waiting on oldest retired ring (``oldest.drain()`` throws ``synchronize()`` error while
       ``ring0`` and ``ring1`` are in ``_retired_rings`` and ``ring2`` is active in ``_upload_rings``):
       ALL three in-flight rings keep strong references across ``_quarantined_rings``,
       ``_retired_rings``, and ``_upload_rings``, and ``free()`` cannot bypass them."""
    sp = SamplingParams(temperature=0.0, top_k=1)

    # Case 1a: max_retired_bytes = 0, ring0 has unfinished copy,
    # requesting a larger ring triggers ring0.drain() whose synchronize() throws!
    for fail_mode in ("sync_current", "query_current"):
        platform = TorchEagerPlatform()
        batch = PersistentBatch(platform, max_rows=16, max_context_len=131_072, page_size=4)
        batch.set_fast_assign_ring(True)
        batch.set_triton_all_page_assign(True)
        batch.set_max_retired_bytes(0)
        batch._assign_pages_fn = _emulate_triton_assign_pages

        copy_evs: list[_FakeEvent] = []
        batch._copy_event_factory = lambda evs=copy_evs: (
            evs.append(_FakeEvent(passed=False, fail_sync=(fail_mode == "sync_current"))) or evs[-1]
        )
        batch._consume_event_factory = lambda: _FakeEvent(passed=True)

        d_init = RowDelta([AddedRow(r, 1 + r, sp) for r in range(8)], Column.of("i32", []), full=True)
        kv_small = StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 2]), Column.of("i32", [0, 1]))
        batch.apply(d_init, StateOps(assign=[kv_small], copy=[], track=[]))
        ring0 = next(iter(batch._upload_rings.values()))
        ring0_host_ptr = ring0.host.data_ptr()
        ring0_dev_ptr = ring0.device.data_ptr()
        if fail_mode == "query_current":
            copy_evs[0].fail_query = True

        # Request >64 KiB ring (20,000 int32s) -> fails inside is_idle() or ring.drain()!
        kv_large = StateAssign(
            "kv.paged",
            Column.of("i32", list(range(8))),
            Column.of("i32", [i * 2500 for i in range(9)]),
            Column.of("i32", list(range(20_000))),
        )
        expected_msg = "synchronize failure" if fail_mode == "sync_current" else "query failure"
        with pytest.raises(RuntimeError, match=expected_msg):
            batch.apply(RowDelta([], Column.of("i32", []), full=False), StateOps(assign=[kv_large], copy=[], track=[]))

        # ring0 MUST NOT be lost: quarantined with strong reference, fast_assign_ring disabled!
        held_all = [*batch._upload_rings.values(), *batch._retired_rings, *batch._quarantined_rings]
        assert ring0 in held_all and ring0 in batch._quarantined_rings
        assert ring0.host.data_ptr() == ring0_host_ptr and ring0.device.data_ptr() == ring0_dev_ptr
        assert batch.fast_assign_ring is False and batch._ring_poisoned is True

        with pytest.raises(RuntimeError, match="quarantined with unknown completion state"):
            batch.set_fast_assign_ring(True)
        with pytest.raises(RuntimeError, match="unknown completion state"):
            batch.free()
        assert len(batch.allocated) >= 2 and "req_to_token" in batch.tensors
        assert ring0 in batch._quarantined_rings

    # Case 2: Oldest retired ring synchronize() throws while ring0 (retired[0]), ring1 (retired[1]),
    # AND ring2 (current active in _upload_rings) are all in flight!
    platform2 = TorchEagerPlatform()
    batch2 = PersistentBatch(platform2, max_rows=32, max_context_len=262_144, page_size=4)
    batch2.set_fast_assign_ring(True)
    batch2.set_triton_all_page_assign(True)
    batch2.set_max_retired_bytes(3 * 1024 * 1024)  # 3.0 MiB budget
    batch2._assign_pages_fn = _emulate_triton_assign_pages

    cons_evs2: list[_FakeEvent] = []
    batch2._copy_event_factory = lambda: _FakeEvent(passed=True)
    batch2._consume_event_factory = lambda: (cons_evs2.append(_FakeEvent(passed=False)) or cons_evs2[-1])

    # Build Ring 0 (1.0 MiB) -> retire via Growth #1 (Ring 1, 1.5 MiB) -> retire via Growth #2 (Ring 2, 2.5 MiB):
    batch2.apply(
        RowDelta([AddedRow(r, 10 + r, sp) for r in range(16)], Column.of("i32", []), full=True),
        StateOps(
            assign=[StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 4]), Column.of("i32", [0, 1, 2, 3]))],
            copy=[],
            track=[],
        ),
    )
    r0 = next(iter(batch2._upload_rings.values()))

    batch2.apply(
        RowDelta([], Column.of("i32", []), full=False),
        StateOps(
            assign=[
                StateAssign(
                    "kv.paged",
                    Column.of("i32", [1, 2, 3, 4]),
                    Column.of("i32", [0, 6000, 12000, 18000, 24000]),
                    Column.of("i32", list(range(24_000))),
                )
            ],
            copy=[],
            track=[],
        ),
    )
    r1 = next(iter(batch2._upload_rings.values()))

    batch2.apply(
        RowDelta([], Column.of("i32", []), full=False),
        StateOps(
            assign=[
                StateAssign(
                    "kv.paged",
                    Column.of("i32", [5, 6, 7, 8]),
                    Column.of("i32", [0, 10000, 20000, 30000, 40000]),
                    Column.of("i32", list(range(40_000))),
                )
            ],
            copy=[],
            track=[],
        ),
    )
    r2 = next(iter(batch2._upload_rings.values()))
    assert batch2._retired_rings == [r0, r1]
    assert list(batch2._upload_rings.values()) == [r2]

    # Arm synchronize() failure on r0's consumer event, then trigger Growth #3 (64,000 int32s -> exceeds 3 MiB):
    r0.consumed[0].fail_sync = True
    with pytest.raises(RuntimeError, match="simulated CUDA event synchronize failure"):
        batch2.apply(
            RowDelta([], Column.of("i32", []), full=False),
            StateOps(
                assign=[
                    StateAssign(
                        "kv.paged",
                        Column.of("i32", [9, 10, 11, 12]),
                        Column.of("i32", [0, 16000, 32000, 48000, 64000]),
                        Column.of("i32", list(range(64_000))),
                    )
                ],
                copy=[],
                track=[],
            ),
        )

    # ALL THREE in-flight rings (r0, r1, r2) MUST retain strong references when Growth #3 aborts!
    all_held2 = [*batch2._upload_rings.values(), *batch2._retired_rings, *batch2._quarantined_rings]
    assert r0 in batch2._quarantined_rings
    assert r1 in all_held2 and not r1.is_idle()
    assert r2 in all_held2 and not r2.is_idle()
    assert batch2.fast_assign_ring is False and batch2._ring_poisoned is True

    # If sticky device error also makes r1's synchronize() fail during free(), r0, r1, and r2 ALL stay held,
    # and free() NEVER bypasses them to release batch2.allocated tables!
    r1.consumed[0].fail_sync = True
    with pytest.raises(RuntimeError):
        batch2.free()
    all_held2_after = [*batch2._upload_rings.values(), *batch2._retired_rings, *batch2._quarantined_rings]
    assert r0 in all_held2_after and r1 in all_held2_after and r2 in all_held2_after
    assert len(batch2.allocated) >= 2 and "req_to_token" in batch2.tensors


@pytest.mark.covers(edges=("data", "state"), kinds=("state",))
@pytest.mark.parametrize("fast_ring", [False, True])
@pytest.mark.parametrize("triton_all", [False, True])
def test_int64_page_and_slot_promotion_across_fallback_and_device_expand_paths(
    fast_ring: bool, triton_all: bool
) -> None:
    """Tables stay ``int32`` while slots fit in ``int32``, dynamically promote to ``int64``
    (preserving active rows) when ``(pid + 1) * page_size`` or ``sid + 1`` exceeds ``int32`` or
    when IDs exceed ``INT32_MAX``, and reject negative or ``int64``-overflowing IDs pre-mutation."""
    page_size = 16
    i32_overflow_pid = (1 << 31) // page_size  # fits in i32 wire column, physical slots >= 2^31
    i32_overflow_sid = (1 << 31) - 1  # fits in i32 wire column, sid + 1 == 2^31
    huge_pid = 3_000_000_000  # exceeds INT32_MAX -> requires i64 packet/upload
    max_i64_pages = (1 << 63) // page_size - 1
    max_i64_pid = max_i64_pages - 1
    max_i64_sid = (1 << 63) - 2

    platform = TorchEagerPlatform()
    batch = PersistentBatch(platform, max_rows=4, max_context_len=1120, page_size=page_size)
    batch.set_fast_assign_ring(fast_ring)
    batch.set_triton_all_page_assign(triton_all)
    batch._assign_pages_fn = _emulate_triton_assign_pages
    batch._copy_event_factory = lambda: _FakeEvent(passed=True)
    batch._consume_event_factory = lambda: _FakeEvent(passed=True)

    sp = SamplingParams(temperature=0.0, top_k=1)
    # Step 1: small i32 assignments keep both req_to_token and slots.swa.slots in torch.int32.
    batch.apply(
        RowDelta([AddedRow(0, 10, sp)], Column.of("i32", []), full=True),
        StateOps(assign=[
            StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 2]), Column.of("i32", [2, 3])),
            StateAssign("swa.slots", Column.of("i32", [0]), Column.of("i32", [0, 1]), Column.of("i32", [4])),
        ]),
    )
    assert batch.binding.buffers()["req_to_token"].dtype == torch.int32
    assert batch.binding.buffers()["slots.swa.slots"].dtype == torch.int32
    gen_before = batch.binding.generation

    # Step 2: i32 IDs whose physical slots exceed INT32_MAX promote both tables to torch.int64
    # while preserving row 0's already-written entries.
    batch.apply(
        RowDelta([AddedRow(1, 20, sp)], Column.of("i32", []), full=False),
        StateOps(assign=[
            StateAssign("kv.paged", Column.of("i32", [1]), Column.of("i32", [0, 1]),
                        Column.of("i32", [i32_overflow_pid])),
            StateAssign("swa.slots", Column.of("i32", [1]), Column.of("i32", [0, 1]),
                        Column.of("i32", [i32_overflow_sid])),
        ]),
    )
    r2t = batch.binding.buffers()["req_to_token"]
    swa = batch.binding.buffers()["slots.swa.slots"]
    assert r2t.dtype == torch.int64 and swa.dtype == torch.int64
    assert batch.binding.generation > gen_before
    # Row 0's earlier entries survived the i32 -> i64 promotion intact.
    assert r2t[1, :2 * page_size].tolist() == list(range(3 * 16, 4 * 16)) + list(range(4 * 16, 5 * 16))
    assert int(swa[1].item()) == 5
    # Row 1 wrote exact 64-bit physical slots >= 2^31.
    assert r2t[2, :page_size].tolist() == list(
        range((i32_overflow_pid + 1) * page_size, (i32_overflow_pid + 2) * page_size)
    )
    assert int(swa[2].item()) == 1 << 31

    # Step 3: i64 IDs > INT32_MAX up to INT64_MAX across both <64 fallback and >=64 device-expand,
    # flanked by unreferenced CSR padding outside [offsets[0]:offsets[-1]].
    small_i64 = Column.of("i64", [-(1 << 62), huge_pid, max_i64_pid, (1 << 62)])
    large_pages = [*([huge_pid] * 63), max_i64_pid]
    large_i64 = Column.of("i64", [-(1 << 62), *large_pages, (1 << 62)])
    batch.apply(
        RowDelta([AddedRow(2, 30, sp), AddedRow(3, 40, sp)], Column.of("i32", []), full=False),
        StateOps(assign=[
            StateAssign("kv.paged", Column.of("i32", [2]), Column.of("i32", [1, 3]), small_i64),
            StateAssign("kv.paged", Column.of("i32", [3]), Column.of("i32", [1, 65]), large_i64),
            StateAssign("swa.slots", Column.of("i64", [2]), Column.of("i64", [0, 1]),
                        Column.of("i64", [max_i64_sid])),
        ]),
    )
    r2t = batch.binding.buffers()["req_to_token"]
    assert int(r2t[3, 0].item()) == (huge_pid + 1) * page_size
    assert int(r2t[3, 2 * page_size - 1].item()) == (1 << 63) - 1
    assert int(r2t[4, 64 * page_size - 1].item()) == (1 << 63) - 1
    assert int(batch.binding.buffers()["slots.swa.slots"][3].item()) == (1 << 63) - 1
    if not triton_all:
        assert batch._kv_fallback_calls >= 1 and batch._kv_triton_calls >= 1

    # Step 4: negative IDs and int64-overflowing IDs fail in _within_limits before mutating rows.
    bad_cases = [
        StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 1]), Column.of("i32", [-1])),
        StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 1]),
                    Column.of("i64", [max_i64_pid + 1])),
        StateAssign("swa.slots", Column.of("i32", [0]), Column.of("i32", [0, 1]),
                    Column.of("i64", [max_i64_sid + 1])),
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError, match="int64 slot range"):
            batch.apply(
                RowDelta([AddedRow(0, 999, sp)], Column.of("i32", [1]), full=False),
                StateOps(assign=[bad]),
            )
        assert set(batch.rows) == {0, 1, 2, 3} and batch.rows[0].request == 10

    # Step 5: StateTrack and StateCopy (including track-only/copy-only calls) reject invalid IDs pre-mutation.
    from core.contracts.records import StateCopy, StateTrack

    for bad_ops in (
        StateOps(track=[StateTrack("swa.slots", Column.of("i32", [0]), Column.of("i32", [-1]), Column.of("i32", [16]))]),
        StateOps(track=[StateTrack("swa.slots", Column.of("i32", [0]), Column.of("i64", [max_i64_sid + 1]),
                                   Column.of("i32", [16]))]),
        StateOps(copy=[StateCopy("swa.slots", "before", Column.of("i32", [-1]), Column.of("i32", [0]))]),
        StateOps(copy=[StateCopy("kv.paged", "after", Column.of("i32", [0]), Column.of("i64", [max_i64_pid + 1]))]),
    ):
        with pytest.raises(ValueError, match="int64 slot range"):
            batch.apply(RowDelta(), bad_ops)
        with pytest.raises(ValueError, match="int64 slot range"):
            batch.apply(RowDelta([AddedRow(0, 888, sp)], full=True), bad_ops)
        assert set(batch.rows) == {0, 1, 2, 3} and batch.rows[0].request == 10

    # Step 6: Idle demotion back to int32 (same kind and switched paged kind) and prepare_spec exception safety.
    batch.apply(RowDelta([], full=True), StateOps())
    assert not batch.rows
    batch.ensure_capacity("kv.paged", 64)
    batch.ensure_capacity("swa.slots", 64)
    assert batch.binding.buffers()["req_to_token"].dtype == torch.int32
    assert batch.binding.buffers()["slots.swa.slots"].dtype == torch.int32

    batch.ensure_capacity("kv.paged", 3 * 10 ** 9)
    assert batch.binding.buffers()["req_to_token"].dtype == torch.int64
    batch.register_paged("kv.small")
    batch.ensure_capacity("kv.small", 8)
    assert batch.binding.buffers()["req_to_token"].dtype == torch.int32
    batch.ensure_capacity("kv.small", 3 * 10 ** 9)
    assert batch.binding.buffers()["req_to_token"].dtype == torch.int64
    batch.set_paged_kinds([])
    assert batch.binding.buffers()["req_to_token"].dtype == torch.int32

    batch.prepare_spec(4, 8, "f32")
    spec_gen = batch.binding.generation
    orig_drafts = batch.binding.buffers()["spec.drafts"]
    orig_alloc = platform.alloc

    def fail_hidden_alloc(dev: int, stream: int, *, shape: tuple[int, ...], dtype: str) -> Any:
        if dtype == "bf16":
            raise MemoryError("simulated hidden alloc failure")
        return orig_alloc(dev, stream, shape=shape, dtype=dtype)

    platform.alloc = fail_hidden_alloc  # type: ignore[method-assign]
    try:
        with pytest.raises(MemoryError, match="simulated hidden alloc failure"):
            batch.prepare_spec(5, 8, "bf16")
    finally:
        platform.alloc = orig_alloc  # type: ignore[method-assign]
    assert batch.spec == (4, 8, "f32") and batch.binding.generation == spec_gen
    assert batch.binding.buffers()["spec.drafts"] is orig_drafts

    batch.free()
