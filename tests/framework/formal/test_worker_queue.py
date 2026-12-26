"""Wire-level worker scheduling, failure boundaries and communicator ownership."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Any, cast

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
import msgspec
import pytest

from core.common.ids import HostId, InstanceId, ProcId, UnitId
from core.context.resources import ResourceKind, Resources
from core.contracts.columns import Column
from core.contracts.records import (STEP_PLAN, AddedRow, BatchPlan, Capacity, Resync, RowDelta, StateAssign,
                                    StateOps, StepStats)
from core.ipc.records import RecordBuilder, decode_record, encode_record, read_sections
from core.worker.unit import DEPTH, WorkerLoop
from executors.pytorch.unit import PyTorchExecutor
from platforms.torch_eager import TorchEagerPlatform
from tests.framework.formal.plane import samples
from tests.framework.formal.replay import controls, trace
from worker.batch.unit import PersistentBatch
from worker.comm import unit as comm


def plan(empty: bool = False) -> BatchPlan:
    rows = [] if empty else [0]
    return BatchPlan(Column.of("i32", rows), Column.of("i32", [1]*len(rows)), Column.of("i32", rows),
                     Column.of("i64", rows), Column.of("u8", rows), "decode", 0)


def encode(epoch: int) -> bytes:
    b = RecordBuilder(STEP_PLAN, epoch, 0).add(BatchPlan.SECTION, plan())
    return encode_record(b.add(RowDelta.SECTION, RowDelta()).add(StateOps.SECTION, StateOps()).build())


class Device:
    def __init__(self) -> None:
        self.pending: dict[int, Any] = {}

    def poll_cache(self) -> None:
        pass

    def quiesce_cache(self) -> None:
        pass

    def capacity(self) -> Capacity:
        return Capacity({"kv.paged": 8})

    def submit(self, epoch: int, delta: RowDelta, plan: BatchPlan, state: StateOps) -> Any:
        step = SimpleNamespace(complete=False, finish=samples, stats=lambda: StepStats(epoch, 1, 1, 1))
        step.ready = lambda: step.complete
        self.pending[epoch] = step
        return step

    def synchronize(self) -> None:
        assert all(step.complete for step in self.pending.values())


class Port:
    def __init__(self) -> None:
        self.generation = 1
        self.block = 0
        self.sent: list[int] = []
        self.caps: list[tuple[int, str]] = []
        self.plans: deque[bytes] = deque()

    def read(self, timeout: float | None = None, **kw: Any) -> bytes | None:
        return self.plans.popleft() if self.plans else None

    def write(self, data: bytes, timeout: float | None = None) -> bool:
        if self.block == 2:
            raise TimeoutError
        if self.block:
            return False
        record = decode_record(data)
        if Capacity.SECTION in record.sections:
            cap = read_sections(record, {Capacity.SECTION: Capacity}).unwrap()[Capacity.SECTION]
            self.caps.append((self.generation, cap.identity))
        else:
            self.sent.append(record.epoch)
        return True


class QueueMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.device, self.port = Device(), Port()
        self.identity = "a"
        self.loop = WorkerLoop(self.device, self.port, self.port, rank=0, clock=lambda: 1.0, idle_wait_s=0,
                               identity=lambda: self.identity)
        self.issued = 0

    @rule()
    def enqueue(self) -> None:
        self.issued += 1
        self.port.plans.append(encode(self.issued))
        self.loop.step()

    @rule(which=st.integers(0, 1))
    def finish(self, which: int) -> None:
        if len(self.loop.taken) > which:
            self.device.pending[self.loop.taken[which].epoch].complete = True
        self.loop.step()

    @rule(block=st.integers(0, 2), moved=st.booleans(), identity=st.sampled_from(["a", "b"]))
    def transport(self, block: int, moved: bool, identity: str) -> None:
        self.identity = identity
        self.port.generation += int(moved)
        self.port.block = block
        self.loop.step()

    @invariant()
    def projection(self) -> None:
        assert DEPTH == 2 and len(self.loop.taken) <= DEPTH
        out = [decode_record(raw) for _, raw in self.loop.outbox]
        assert [i for i, r in enumerate(out) if Capacity.SECTION in r.sections] == ([0] if self.loop.announcing else [])
        answered = self.port.sent + [r.epoch for r in out if Capacity.SECTION not in r.sections]
        assert all(self.device.pending[i].complete for i in answered)
        assert answered + [t.epoch for t in self.loop.taken] == list(range(1, len(self.device.pending)+1))
        assert self.loop.epoch == (self.port.sent[-1] if self.port.sent else None)
        if not self.loop.announcing and self.port.caps:
            assert self.port.caps[-1] == (self.loop.announced_on, self.loop.announced_as)

    def teardown(self) -> None:
        self.port.block = 0
        for step in self.device.pending.values():
            step.complete = True
        self.loop.quiesce()
        assert self.port.sent == list(self.device.pending)
        assert not self.loop.taken and not self.loop.outbox and not self.loop.announcing


TestQueue = QueueMachine.TestCase
TestQueue.settings = settings(max_examples=80, stateful_step_count=40, deadline=None, derandomize=True)


@pytest.mark.parametrize("epoch", [0, -1])
def test_nonpositive_result_does_not_ack_capacity(epoch: int) -> None:
    port = Port()
    device = Device()
    loop = WorkerLoop(device, port, port, rank=0, idle_wait_s=0)
    port.plans.append(encode(epoch))
    loop.step()
    device.pending[epoch].complete = True
    loop._finish_ready()
    port.generation += 1  # a write is the first observation of this change
    loop._flush()
    assert loop.announced_on == 1 and loop.epoch is None
    loop.step()
    assert port.caps == [(1, ""), (2, "")]


def test_quiesce_timeout_preserves_exact_unwritten_suffix() -> None:
    port = Port()
    loop = WorkerLoop(Device(), port, port, rank=0, idle_wait_s=0, quiesce_timeout_s=0)
    port.block = 2
    loop.step()
    with pytest.raises(TimeoutError):
        loop.quiesce()
    assert loop.announcing and len(loop.outbox) == 1
    port.block = 0
    loop.quiesce_timeout_s = 1
    loop.quiesce()
    assert port.caps == [(1, "")] and not loop.announcing


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("full", [False, True])
def test_failed_page_upload_must_force_full_resync(empty: bool, full: bool) -> None:
    platform = TorchEagerPlatform()
    batch = PersistentBatch(platform, 2, 8, 2)
    plans = SimpleNamespace(get=lambda key: None, buckets=lambda phase: (), required=False)
    ex = PyTorchExecutor(platform, batch, cast(Any, plans), None, {})
    initial = RowDelta([AddedRow(0, 1)], full=True)
    batch.apply(initial, StateOps())
    batch.triton_all_page_assign = True

    def fault(*args: Any) -> None:
        raise RuntimeError("after CPU row append, before GPU update")

    batch._assign_pages_fn = fault
    assign = StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 1]), Column.of("i32", [4]))
    try:
        with pytest.raises(RuntimeError, match="CPU row"):
            ex.submit(1, initial if full else RowDelta(), plan(empty), StateOps(assign=[assign]))
        assert batch.ids("kv.paged")[0] == [4] and batch.tensors["req_to_token"][1, 0].item() == 0
        assert batch.rebuilt
        assert isinstance(ex.submit(2, RowDelta(), plan(empty), StateOps()), Resync)
        batch._assign_pages_fn = None
        ex.submit(3, initial, plan(True), StateOps(assign=[assign]))
        assert not batch.check(RowDelta(), plan()) and batch.tensors["req_to_token"][1, :2].tolist() == [10, 11]
    finally:
        batch.free()


def test_empty_rank_supersede_failure_is_inside_the_same_fence() -> None:
    platform = TorchEagerPlatform()
    batch = PersistentBatch(platform, 2, 8, 2)

    def fail(*args: Any) -> None:
        raise RuntimeError("supersede")

    spec = SimpleNamespace(settle=lambda: None, supersede=fail)
    ex = PyTorchExecutor(platform, batch, cast(Any, None), None, {}, spec=cast(Any, spec))
    with pytest.raises(RuntimeError, match="supersede"):
        ex.submit(1, RowDelta(full=True), plan(True), StateOps())
    assert batch.rebuilt
    batch.free()


def fake_dist(monkeypatch: pytest.MonkeyPatch, events: list[str], fail: bool) -> None:
    def reduce(*args: Any, **kw: Any) -> None:
        if fail:
            raise RuntimeError("warmup")

    monkeypatch.setattr(comm, "torch", SimpleNamespace(zeros=lambda *args, **kwargs: 0))
    monkeypatch.setattr(comm, "dist", SimpleNamespace(
        is_initialized=lambda: True, get_rank=lambda: 0, get_world_size=lambda: 2,
        new_group=lambda *a, **kw: "handle", all_reduce=reduce, destroy_process_group=events.append))
    monkeypatch.setenv("TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES", "1")


def test_warmup_failure_releases_unpublished_device_group(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    fake_dist(monkeypatch, events, True)
    with pytest.raises(RuntimeError, match="warmup"):
        comm.join(2, 0, "", "nccl", 10)
    assert events == ["handle"]


@pytest.mark.parametrize("rollback", [False, True])
def test_scale_down_and_rollback_keep_process_group(monkeypatch: pytest.MonkeyPatch, rollback: bool) -> None:
    events: list[str] = []
    fake_dist(monkeypatch, events, False)
    pool = Resources(None)
    owner = InstanceId(ProcId(HostId("h"), "worker", 0), UnitId("worker.comm"), 1)
    undo: list[Any] = []
    groups: list[comm.Group] = []

    def retain(*a: Any, **kw: Any) -> Any:
        value, release = pool.retain(owner, *a, **kw)
        assert release is not None
        undo.append(release)
        return value

    ctx = SimpleNamespace(instance=owner, retain=retain, provide=lambda _, group: groups.append(group))
    cfg = {"comm.size": 2, "comm.rendezvous": "fixed", "comm.device_backend": "nccl", "comm.timeout_s": 5}
    comm.Unit(ctx, cfg)
    for kind in (ResourceKind.BACKING, ResourceKind.GRAPH, ResourceKind.DESCRIPTOR):
        _, drop = pool.retain(owner, kind.name, 0, lambda: kind.name, events.append, kind)
        undo.append(drop)
    pool.begin(1)
    for drop in undo:
        drop()
    comm.Unit(ctx, {"comm.size": 1})
    assert groups[-1].size == 1 and events == []
    if rollback:
        owner = msgspec.structs.replace(owner, generation=2)
        ctx.instance = owner
        comm.Unit(ctx, cfg)
        assert groups[0] is groups[-1]
        undo[0]()  # stale cleanup cannot close a reclaimed handle
    pool.finish(1)
    assert events == ["GRAPH", "DESCRIPTOR", *([] if rollback else ["handle"]), "BACKING"]
    if rollback:
        assert groups[0].device_group == "handle"
        undo[-1]()
        assert events[-1] == "handle"
    with pytest.raises(ValueError, match="new process"):
        comm.join(3, 0, "", "nccl", 5)


@pytest.mark.parametrize("case", controls("WorkerQueue", witnesses_only=True))
def test_loop_trace_with_one_credit_at_a_time(case: str) -> None:
    class Credit(Port):
        def write(self, data: bytes, timeout: float | None = None) -> bool:
            sent = super().write(data, timeout)
            self.block = 1
            return sent

    port, device = Credit(), Device()
    loop = WorkerLoop(device, port, port, rank=0, idle_wait_s=0)
    complete: set[int] = set()
    for s in trace("WorkerQueue", case):
        op = s["op"]
        if op in ("start", "announce"):
            loop._announce()
        elif op == "take":
            loop._take(encode(s["taken"]-1))
        elif op == "finish":
            step, = set(s["done"])-complete
            complete.add(step)
            device.pending[step-1].complete = True
            loop._finish(next(t for t in loop.taken if t.epoch == step-1))
        elif op == "release":
            # The implementation drains a whole contiguous prefix atomically.
            loop._release()
        elif op in ("capacity", "reply"):
            port.block = 0
            loop._flush()
        elif op == "move":
            port.generation += 1
        elif op == "sync":
            device.synchronize()
        assert loop.announcing == s["latch"] and (loop.announced_on or 0) == s["told"]
        assert port.sent == list(range(s["delivered"]))
        assert (loop.epoch or 0) == s["last"]
        assert len(loop.taken) <= 2 and len(device.pending)-len(loop.taken) >= s["released"]
        assert all(t.epoch+1 in complete for t in loop.taken if t.answer is not None)
