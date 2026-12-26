"""Deterministic step-stream endpoints for exercising the real scheduler without a GPU."""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from pathlib import Path
import tomllib
from typing import Any

from core.common.ids import HostId
from core.contracts.columns import Column
from core.contracts.policy import Candidate, StepView, Take
from core.contracts.records import (STEP_PLAN, STEP_RESULT, BatchPlan, Capacity, RowDelta, Sampled,
                                    StateOps)
from core.contracts.requests import REQUESTS, TOKENS, AbortRequest, NewRequest, Requests, TokenEvents
from core.contracts.sampling import SamplingParams
from core.contracts.serving import ReturnRoute
from core.contracts.state import StateDecl
from core.ipc.records import RecordBuilder, decode_record, encode_record, read_sections
from core.ipc.stream import StreamAddress
from core.sched.loop import Scheduler, Settings
from core.state.alloc.unit import JointLedger, Unit as AllocUnit
from core.state.alloc.radix import Node, RadixLedger, RadixTree
from sched.reqs.unit import RequestTable

KV = "kv.paged"
SLOT = "gdn.slots"
PAGE = StateDecl(KV, 0, {}, "request", tokens_per_item=2)
TRACK = StateDecl(SLOT, 1, {}, "slot", checkpoint_mode="track", checkpoint_align=2)
SNAPSHOT = StateDecl("other.slots", 2, {}, "slot", checkpoint_mode="snapshot")
ROUTE = StreamAddress(HostId("frontend"), shm="client")


def request(rid: int = 1, prompt: Sequence[int] = (3, 4), limit: int = 8, *,
            stop: Sequence[int] = ()) -> NewRequest:
    return NewRequest(rid, Column.of("i64", prompt), SamplingParams(seed=7), limit, list(stop))


def samples(rows: Sequence[int] = (0,), tokens: Sequence[int] = (7,),
            counts: Sequence[int] | None = None) -> Sampled:
    return Sampled(Column.of("i32", rows), Column.of("i32", counts if counts is not None else [len(tokens)]),
                   Column.of("i64", tokens))


class Pipe:
    def __init__(self) -> None:
        self.generation = 1
        self.blocks = False
        self.records: deque[bytes] = deque()

    def read(self, timeout: float | None = None) -> bytes | None:
        return self.records.popleft() if self.records else None

    def write(self, data: bytes, timeout: float | None = None) -> bool:
        if self.blocks:
            return False
        self.records.append(data)
        return True

    def abandon(self) -> None:
        self.generation += 1


class First:
    """Always choose prompt chunks first, subject to the scheduler's two budgets."""

    def order(self, waiting: Sequence[Candidate]) -> list[int]:
        return [c.request for c in waiting]

    def compose(self, view: StepView) -> list[Take]:
        budget = view.token_budget
        chosen = []
        for c in view.prefilling + view.waiting[:view.free_rows]:
            n = min(c.prompt - c.planned, budget)
            if n:
                chosen.append(Take(c.request, n))
                budget -= n
        return chosen or [Take(c.request, 1) for c in view.decoding]


class Context:
    def __init__(self) -> None:
        self.services: dict[str, Any] = {}
        self.hooks: dict[str, Any] = {}
        self.actions: dict[str, Any] = {}

    def use(self, key: str) -> Any:
        return self.services[key]

    def get(self, key: str) -> Any:
        return self.services.get(key)

    def provide(self, key: str, value: Any) -> None:
        self.services[key] = value

    def on_config(self, key: str, fn: Any) -> None:
        self.hooks[key] = fn

    def on_action(self, key: str, handler: Any) -> None:
        self.actions[key] = handler


def configuration(domains: int, tp: int, draft: int, cached: bool) -> dict[str, Any]:
    values = {}
    for package in ("core/state/alloc", "core/sched"):
        manifest = Path(__file__).parents[3] / "engine" / package / "unit.toml"
        config = tomllib.loads(manifest.read_text())["config"]
        values.update({name: spec["default"] for name, spec in config.items()})
    return {**values, "alloc.states": [PAGE, TRACK], "alloc.mamba_track_interval": 4, "state.kv.page_size": 2,
            "alloc.radix_cache": cached, "sched.domains": domains, "holder.sleep": False,
            "spec.algorithm": "verify" if draft else "", "spec.num_draft_tokens": draft,
            "sched.workers": [{"host": "h", "role": "worker", "index": i} for i in range(domains * tp)]}


class Plane:
    def __init__(self, *, domains: int = 1, tp: int = 1, cached: bool = False, depth: int = 2,
                 draft: int = 0, batch: int = 4, budget: int = 16,
                 ledgers: Sequence[JointLedger | RadixLedger] | None = None) -> None:
        self.table = RequestTable()
        self.requests, self.outputs = Pipe(), Pipe()
        self.results = [Pipe() for _ in range(domains * tp)]
        self.plans = [Pipe() for _ in self.results]
        self.ident = "v1"
        self.now = 1.0
        self.items = {KV: 64, SLOT: 32}
        self.ledgers: list[JointLedger | RadixLedger]
        if ledgers is None:
            ctx = Context()
            AllocUnit(ctx, configuration(domains, tp, draft, cached))
            self.ledgers = ctx.use("ledger.domains@1")
        else:
            self.ledgers = list(ledgers)
        self.loop = Scheduler(table=self.table, order=First(), compose=First(), requests=self.requests,
                              plans=self.plans, results=self.results, tokens_to=lambda _: self.outputs,
                              discard=lambda _: None, ledgers=self.ledgers, identity=lambda: self.ident,
                              clock=lambda: self.now, depth=lambda: depth,
                              settings=Settings(max_batch=batch, token_budget=budget,
                                                draft_tokens=draft, idle_wait_s=0, step_timeout_s=5))
        self.loop._adopt()
        for rank in range(len(self.results)):
            self.answer(rank, 0, Capacity(self.items, self.ident))
        assert self.loop._ready

    def submit(self, *new: NewRequest, cancel: Sequence[int] = (), route: StreamAddress = ROUTE) -> None:
        req = Requests(list(new), [AbortRequest(i) for i in cancel])
        record = RecordBuilder(REQUESTS, 0).add(req.SECTION, req).add(ReturnRoute.SECTION, ReturnRoute(route))
        self.requests.write(encode_record(record.build()))
        self.loop._ingest()
        self.loop._flush_routes()

    def plan(self) -> int:
        assert self.loop._plan(), self.loop.report()
        self.loop._flush()
        return self.table.last_submitted

    def read_plan(self, rank: int, epoch: int) -> tuple[BatchPlan, RowDelta, StateOps]:
        record = decode_record(self.plans[rank].records.popleft())
        assert (record.schema, record.rank, record.epoch) == (STEP_PLAN, rank, epoch)
        parts = read_sections(record, {c.SECTION: c for c in (BatchPlan, RowDelta, StateOps)}).unwrap()
        return parts[BatchPlan.SECTION], parts[RowDelta.SECTION], parts[StateOps.SECTION]

    def answer(self, rank: int, epoch: int, *sections: Any, collect: bool = True) -> None:
        record = RecordBuilder(STEP_RESULT, epoch, rank)
        for part in sections:
            record.add(part.SECTION, part)
        self.results[rank].write(encode_record(record.build()))
        if collect:
            self.loop._collect()

    def events(self) -> list[TokenEvents]:
        self.loop._flush_routes()
        out = []
        while self.outputs.records:
            record = decode_record(self.outputs.records.popleft())
            assert record.schema == TOKENS
            out.append(read_sections(record, {TokenEvents.SECTION: TokenEvents}).unwrap()[TokenEvents.SECTION])
        return out

    def check(self) -> None:
        flights = self.loop.flights
        assert len(flights) <= self.loop.depth()
        assert [f.epoch for f in flights] == sorted(self.table.steps)
        for f in flights:
            assert f.rows == self.table.steps[f.epoch].rows
            assert self.table.last_retired < f.epoch <= self.table.last_submitted
        rows = [r.row for r in self.table.entries() if r.row is not None]
        assert len(rows) == len(set(rows))
        for rid, r in self.table.requests.items():
            assert r.pending == {f.epoch for f in flights if rid in f.rows.values()}
            if r.row is not None:
                assert self.ledgers[self.loop._domain(r.row)].items(rid)[KV]
        for ledger in self.ledgers:
            assert ledger.check() == []


def seed(ledger: RadixLedger, tokens: Sequence[int]) -> Node:
    """Install the contents of a completed cache restore through the public lease API."""
    lease = ledger.lease(ledger.tree.root, len(tokens) // ledger.page, slot=True)
    assert lease and ledger.graft(lease, tokens)
    hit = ledger.tree.match(tokens)
    assert hit.prefix == len(tokens)
    return hit.node


def flatten(tree: RadixTree) -> dict[tuple[int, ...], Node]:
    """Decode edges directly; do not ask match(), path(), or pages_to() for the answer."""
    stack: list[tuple[tuple[int, ...], Node]] = [((), tree.root)]
    out = {}
    while stack:
        prefix, parent = stack.pop()
        for head, child in parent.children.items():
            assert head == child.key[:tree.page_bytes] and child.parent is parent
            key = prefix + tuple(memoryview(child.key).cast("q"))
            assert key not in out and child.depth == len(key)
            assert len(child.key) == len(child.pages) * tree.page_bytes > 0
            out[key] = child
            stack.append((key, child))
    assert len(out) == len(set(out.values()))
    return out
