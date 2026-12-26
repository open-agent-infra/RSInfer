"""Real worker FIFO, fresh-worker full plans, and retry paths with speculative decoding."""
from __future__ import annotations

import itertools

import pytest

from core.contracts.policy import StepView, Take
from core.contracts.records import BatchPlan, Capacity, RowDelta, Sampled, StateOps, StepStats
from core.state.alloc.radix import RadixLedger
from core.worker.unit import DEPTH, WorkerLoop
from tests.framework.formal.plane import KV, SLOT, Plane, request, samples, seed


class Completion:
    def __init__(self, epoch: int) -> None:
        self.epoch = epoch
        self.complete = False

    def ready(self) -> bool:
        return self.complete

    def finish(self) -> Sampled:
        return samples(tokens=[10+self.epoch])

    def stats(self) -> StepStats:
        return StepStats(self.epoch, 1, 2, 3)


class Device:
    def __init__(self) -> None:
        self.pending: dict[int, Completion] = {}
        self.plans: dict[int, tuple[RowDelta, BatchPlan, StateOps]] = {}

    def poll_cache(self) -> None:
        pass

    def quiesce_cache(self) -> None:
        pass

    def capacity(self) -> Capacity:
        return Capacity({KV: 64, SLOT: 32})

    def submit(self, epoch: int, delta: RowDelta, plan: BatchPlan, state: StateOps) -> Completion:
        job = self.pending[epoch] = Completion(epoch)
        self.plans[epoch] = delta, plan, state
        return job

    def synchronize(self) -> None:
        assert all(job.complete for job in self.pending.values())


def worker(p: Plane, rank: int) -> tuple[WorkerLoop, Device]:
    device = Device()
    loop = WorkerLoop(device, p.plans[rank], p.results[rank], rank=rank, idle_wait_s=0, clock=lambda: p.now,
                      identity=lambda: p.ident)
    return loop, device


@pytest.mark.covers(edges=("data", "call"), kinds=("logic",))
def test_all_device_completion_permutations() -> None:
    assert DEPTH == 2
    for sequence in itertools.permutations(itertools.product((0, 1), (1, 2))):
        p = Plane(tp=2, batch=1, cached=True)
        workers = [worker(p, i) for i in (0, 1)]
        p.submit(request(limit=2))
        for n in (1, 2):
            p.plan()
            for loop, device in workers:
                loop.step()
                delta, plan, _ = device.plans[n]
                assert delta.full == (n == 1)
                assert list(plan.from_previous.values()) == [n-1]
            p.loop._collect()
            p.check()
        assert not p.loop._plan()
        completed = set()
        emitted = []
        for rank, e in sequence:
            loop, device = workers[rank]
            device.pending[e].complete = True
            completed.add((rank, e))
            loop.step()
            p.loop._collect()
            frontier = 2 if len(completed) == 4 else 1 if {(0, 1), (1, 1)} <= completed else 0
            emitted += [int(i) for event in p.events() for i in event.tokens.values()]
            assert max(p.table.last_retired, 0) == frontier
            assert emitted == [11, 12][:frontier]
            assert bool(p.table.requests) == (frontier < 2)
            p.check()


def test_full_on_replacement_cannot_accept_a_rebased_prefix() -> None:
    p = Plane(cached=True, batch=1)
    ledger = p.ledgers[0]
    assert isinstance(ledger, RadixLedger)
    seed(ledger, [1, 2])
    p.plans[0].generation += 1
    p.results[0].generation += 1
    loop, device = worker(p, 0)
    p.submit(request(prompt=[1, 2, 3], limit=1))
    p.plan()
    loop.step()
    delta, plan, ops = device.plans[1]
    assert delta.full and list(plan.positions.values()) == [2] and ops.copy
    assert p.table.requests[1].computed == 0
    # The new worker can accept a full delta, but never had the source bytes.
    device.pending[1].complete = True
    loop.step()
    p.loop._collect()
    assert not p.events() and p.loop.fault is None
    assert p.plan() == 2
    loop.step()
    delta, plan, ops = device.plans[2]
    assert delta.full and list(plan.positions.values()) == [0] and not ops.copy
    device.pending[2].complete = True
    loop.step()
    p.loop._collect()
    assert list(p.events()[0].tokens.values()) == [12]
    p.check()


def test_speculative_retry_filters_a_mixed_policy_decision() -> None:
    class Mixed:
        def compose(self, view: StepView) -> list[Take]:
            if view.waiting:
                return [Take(3, 2)]
            return [Take(2, 2), Take(1, 1)]

    p = Plane(batch=3, budget=2, draft=3)
    p.answer(0, 0, Capacity({KV: 13, SLOT: 3}, p.ident))
    p.submit(request(limit=4))
    p.plan()
    p.read_plan(0, 1)
    p.answer(0, 1, samples())
    p.submit(request(2, prompt=[1, 2, 3, 4], limit=4))
    p.plan()
    p.read_plan(0, 2)
    p.answer(0, 2, samples([1]))
    p.submit(request(3, limit=4))
    p.loop.compose = Mixed()
    p.plan()
    plan, _, _ = p.read_plan(0, 3)
    assert p.loop.turned_away == {3: 0}
    assert plan.phase == "prefill" and list(plan.rows.values()) == [1]
    assert not p.loop.flights[0].speculative
    p.check()


@pytest.mark.parametrize("count", [0, 2])
@pytest.mark.parametrize("chunk", [False, True])
def test_final_prompt_row_requires_one_input_for_next_decode(count: int, chunk: bool) -> None:
    p = Plane(budget=4, depth=1)
    p.submit(request())
    if chunk:
        p.submit(request(2, prompt=[8, 9, 10]))
    p.plan()
    p.answer(0, 1, samples([0, 1] if chunk else [0], [7]*count, [count, 0] if chunk else [count]))
    assert p.loop.fault and p.table.last_retired == -1
    assert p.table.requests[1].computed == 0 and not p.table.requests[1].output_ids
    assert not p.loop._plan() and all(event.errors for event in p.events())


def test_known_prompt_continuation_can_skip_sampling() -> None:
    p = Plane(budget=4, depth=1)
    p.submit(request(), request(2, prompt=[8, 9, 10]))
    p.plan()
    p.answer(0, 1, samples([0, 1], [7], [1, 0]))
    assert not p.loop.fault and p.table.requests[2].computed == 2
    assert not p.table.requests[2].output_ids
    assert p.plan() == 2
