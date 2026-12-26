"""Ledger refinement against tagged physical pages and slot contents, with no GPU."""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule
import pytest

from core.contracts.ledger import Reserved
from core.state.alloc.radix import Lease, Node, RadixLedger
from core.state.alloc.unit import Unit
from tests.framework.formal.plane import KV, PAGE, SNAPSHOT, TRACK, Context, configuration, flatten, seed
from tests.framework.formal.replay import controls, trace

type Tokens = tuple[int, ...]
PROMPTS = ((1, 2, 3, 4, 5, 6, 7), (1, 2, 3, 4, 5, 6, 8, 9), (1, 2, 3, 4, 7, 8),
           (1, 2, 9, 9, 8), (4, 5, 1, 2), (1, 2, 3, 4, 5, 6, 7, 9, 9, 8, 1))
PROMPT = st.sampled_from(PROMPTS)


def partition(led: RadixLedger) -> dict[Tokens, Node]:
    """Reconstruct every root path, item owner and lock multiplicity from outstanding leases."""
    nodes = flatten(led.tree)
    path_locks: Counter[Node] = Counter({led.tree.root: 1})
    state_locks: Counter[Node] = Counter()
    keys = {n: k for k, n in nodes.items()}
    keys[led.tree.root] = ()
    pages = [p for n in nodes.values() for p in n.pages]
    states = [n.state for n in nodes.values() if n.state is not None]

    def pin(node: Node) -> None:
        assert node in keys
        if led.slot_kind is not None and node is not led.tree.root:
            state_locks[node] += 1
        k = keys[node]
        for prefix, ancestor in nodes.items():
            if k[:len(prefix)] == prefix:
                path_locks[ancestor] += 1

    for lease in led.leases:
        pin(lease.node)
        pages.extend(lease.pages)
        if lease.slot is not None:
            states.append(lease.slot)
    for h in led.holdings.values():
        pin(h.anchor)
        if h.restore_from is not None:
            assert not h.restored and h.restore_from.state is not None
            pin(h.restore_from)
        assert len(h.pages) == len(set(h.pages)) and h.own <= set(h.pages)
        locked = led.tree.pages_to(h.anchor)
        for i, item in enumerate(h.pages):
            if item not in h.own:
                assert i < len(locked) and locked[i] == item, "unprotected page alias"
        pages.extend(h.own)
        if led.slot_kind is not None:
            assert h.run is not None and len(h.track) == 2 and h.next_idx in (0, 1)
            states.extend([h.run, *h.track])
        else:
            assert h.run is None and not h.track
        assert 0 <= h.committed <= len(h.pages)*led.page
    for n in keys:
        assert (n.kv_lock, n.state_lock) == (path_locks[n], state_locks[n])
    assert len(states) == len(set(states))
    for kind, cap in led.capacity.items():
        stack = led.free[kind]
        assert 0 <= stack.fresh <= cap
        occupied = pages if kind == KV else states
        assert sorted([*occupied, *stack.returned]) == list(range(stack.fresh, cap))
    assert not led.check()
    return nodes


@dataclass
class Session:
    tokens: Tokens
    prompt: int
    cursor: int
    anchor: int
    closing: bool = False


@dataclass
class Step:
    epoch: int
    rid: int
    n: int
    decode: bool
    assignment: Reserved


class LedgerMachine(RuleBasedStateMachine):
    """Materialize writes only after worker completion. Compare every readable byte's logical tag."""

    @initialize(mode=st.sampled_from(["paged", "track", "snapshot"]), draft=st.sampled_from([0, 2, 3, 4]),
                cap=st.sampled_from([-1, 1, 2]), replay=st.integers(1, 3))
    def create(self, mode: str, draft: int, cap: int, replay: int) -> None:
        slots = [] if mode == "paged" else [TRACK if mode == "track" else SNAPSHOT]
        ctx = Context()
        cfg = configuration(1, 1, draft, True)
        cfg.update({"alloc.states": [PAGE, *slots], "alloc.mamba_max_states_per_path": cap,
                    "alloc.prefix_replay_tokens": replay})
        Unit(ctx, cfg)
        self.led: RadixLedger = ctx.use("ledger@1")
        self.led.set_capacity({KV: 22, **{k.kind: 12 for k in slots}})
        self.draft = draft
        self.epoch = 0
        self.live: dict[int, Session] = {}
        self.queue: deque[Step] = deque()
        self.void = False
        self.transfers: list[tuple[Lease, Tokens]] = []
        self.readers: list[tuple[Lease, int | None, list[int]]] = []
        self.page_bytes: dict[tuple[int, int], int] = {}
        self.slot_bytes: dict[int, Tokens] = {}

    def tag_pages(self, pages: Sequence[int], data: Tokens, start: int, end: int, base: int = 0) -> None:
        for i in range(start, end):
            self.page_bytes[pages[(i-base)//2], i % 2] = data[i]

    def check_slot(self, slot: int, tokens: Tokens) -> None:
        assert self.slot_bytes.get(slot) == tokens

    def check_pages(self, pages: Sequence[int], tokens: Tokens) -> None:
        for i, t in enumerate(tokens):
            assert self.page_bytes.get((pages[i//2], i % 2)) == t

    @rule(rid=st.integers(1, 4), prompt=PROMPT, cancel=st.booleans())
    def admit(self, rid: int, prompt: Tokens, cancel: bool) -> None:
        if rid in self.live or len(self.queue) == 2 or self.void:
            return
        led = self.led
        size = len(prompt) + 9
        e = self.epoch + 1
        result = led.admit(rid, prompt, size, e)
        if result is None:
            led.release(rid, self.epoch)
            return
        h = led.holdings[rid]
        assert result.items == led.items(rid)
        if cancel:
            led.cancel(rid, e)
            return
        suffix = tuple(range(10*rid, 10*rid+12))
        self.live[rid] = Session(prompt + suffix, len(prompt), result.prefix, h.anchor.depth)
        self.issue(rid, 4, False)

    @rule(rid=st.integers(1, 4), n=st.sampled_from([2, 4, 16]), cancel=st.booleans())
    def issue(self, rid: int, n: int, cancel: bool) -> None:
        if rid not in self.live or self.live[rid].closing or self.void or len(self.queue) >= 2:
            return
        led, s = self.led, self.live[rid]
        start = s.cursor + sum(w.n for w in self.queue if w.rid == rid)
        decode = start >= s.prompt
        if decode:
            n = self.draft or 1
        else:
            n = led.prefill_end(start, min(s.prompt, start+n), s.prompt) - start
        if start + n > s.prompt + 9:
            return
        assert n > 0
        e = self.epoch + 1
        ops = led.reserve(rid, start+n, e, speculative=decode and bool(self.draft))
        assert ops is not None
        if cancel:
            led.cancel(rid, e)
            return
        self.queue.append(Step(e, rid, n, decode, ops))
        self.epoch = e

    @precondition(lambda self: bool(self.queue))
    @rule(accepted=st.integers(1, 4), refuse=st.booleans())
    def retire(self, accepted: int, refuse: bool) -> None:
        w = self.queue.popleft()
        s = self.live[w.rid]
        h = self.led.holdings[w.rid]
        self.void |= refuse
        spec = w.decode and self.draft > 0
        n = min(accepted, self.draft) if spec else w.n
        if not self.void:
            ops = w.assignment
            start, end = s.cursor, s.cursor + n
            if ops.restore:
                assert h.restore_from and h.restore_from.state is not None
                self.check_slot(h.restore_from.state, s.tokens[:start])
                assert ops.restore == {self.led.slot_kind: (h.restore_from.state, h.run)}
            self.tag_pages(h.pages, s.tokens, start, end)
            if h.run is not None:
                self.slot_bytes[h.run] = s.tokens[:end]
            assignments: list[tuple[str, int, int]] = []
            for k, (dst, pos) in ops.track.items():
                if pos < 0:
                    assert spec and pos == -self.led.decode_grid
                    pos = end - end % -pos
                    if pos <= start:
                        continue
                assignments.append((k, dst, pos))
            for k, src, dst in ops.snapshot:
                assert src == h.run
                assignments.append((k, dst, end))
            for k, dst, pos in assignments:
                assert start < pos <= end and pos % self.led.grid == 0
                assert k == self.led.slot_kind and dst in h.track
                self.slot_bytes[dst] = s.tokens[:pos]
            s.cursor = end
        self.led.retire(w.epoch, ran=not self.void, advanced={w.rid: n} if spec else None)
        if not self.void and not w.decode and not s.closing:
            self.led.commit(w.rid, s.tokens[:s.prompt])
        if not self.queue:
            self.void = False
        if w.rid not in self.led.holdings:
            assert s.closing and all(v.rid != w.rid for v in self.queue)
            del self.live[w.rid]

    @rule(rid=st.integers(1, 4))
    def release(self, rid: int) -> None:
        if rid in self.live and not self.live[rid].closing:
            s = self.live[rid]
            s.closing = True
            last = max((w.epoch for w in self.queue if w.rid == rid), default=self.led.retired)
            self.led.release(rid, last, s.tokens[:s.cursor])
            if last <= self.led.retired:
                del self.live[rid]

    @rule(tokens=PROMPT, incremental=st.booleans())
    def begin(self, tokens: Tokens, incremental: bool) -> None:
        led = self.led
        if led.stale:
            return
        tokens = tokens[:len(tokens)//led.page*led.page]
        base = led.tree.match(tokens).node if incremental else led.tree.root
        if base.depth == len(tokens):
            return
        lease = led.lease(base, (len(tokens) - base.depth) // led.page, slot=True)
        if lease:
            self.transfers.append((lease, tokens))

    @precondition(lambda self: bool(self.transfers))
    @rule(index=st.integers(0, 8), ok=st.booleans())
    def finish(self, index: int, ok: bool) -> None:
        lease, tokens = self.transfers.pop(index % len(self.transfers))
        if ok:
            start = lease.node.depth
            self.tag_pages(lease.pages, tokens, start, len(tokens), start)
            if lease.slot is not None:
                self.slot_bytes[lease.slot] = tokens
            self.led.graft(lease, tokens)
        else:
            self.led.end_lease(lease)

    @rule(prompt=PROMPT)
    def pin(self, prompt: Tokens) -> None:
        node = self.led.tree.match(prompt).node
        if node.depth and not self.led.stale:
            lease = self.led.lease(node)
            assert lease
            self.readers.append((lease, node.state, self.led.tree.pages_to(node)))

    @precondition(lambda self: bool(self.readers))
    @rule()
    def unpin(self) -> None:
        self.led.end_lease(self.readers.pop(0)[0])

    @rule(tier=st.booleans(), n=st.integers(1, 5))
    def pressure(self, tier: bool, n: int) -> None:
        tree = self.led.tree
        a, b = tree.evict_states(n) if tier else tree.evict_pages(n)
        self.led.free[KV].extend(a)
        if self.led.slot_kind:
            self.led.free[self.led.slot_kind].extend(b)

    @rule()
    def flush(self) -> None:
        self.led.flush()
        assert self.led.stale == bool(self.live or self.transfers or self.readers)

    @invariant()
    def physical(self) -> None:
        led = self.led
        assert set(led.leases) == {r for r, _, _ in self.readers} | {r for r, _ in self.transfers}
        for lease, state, pages in self.readers:
            assert lease.node.state == state and led.tree.pages_to(lease.node) == pages
        nodes = partition(led)
        for key, node in nodes.items():
            self.check_pages(led.tree.pages_to(node), key)
            if node.state is not None:
                self.check_slot(node.state, key)
        assert led.holdings.keys() == self.live.keys()
        assert led.reservations.keys() == {(w.epoch, w.rid) for w in self.queue}
        for rid, s in self.live.items():
            h = led.holdings[rid]
            assert s.anchor <= h.anchor.depth <= s.cursor and h.committed == s.cursor
            s.anchor = h.anchor.depth
            self.check_pages(h.pages, s.tokens[:s.cursor])
            if h.last_seqlen:
                self.check_slot(h.track[h.last_idx], s.tokens[:h.last_seqlen])
            if h.prev_seqlen:
                self.check_slot(h.track[1-h.last_idx], s.tokens[:h.prev_seqlen])
        for rid, prompt in enumerate(PROMPTS, 100):
            limit = max(0, len(prompt)-led.replay_tokens)
            whole = [len(k) for k, node in nodes.items() if node.state is not None and
                     len(k) <= limit and prompt[:len(k)] == k]
            expected = 0 if led.stale else max(whole, default=0)
            kv = max((i for i in range(2, limit+1, 2) if any(k[:i] == prompt[:i] for k in nodes)), default=0)
            assert led._resolve_match(rid, prompt).kv == (0 if led.stale else kv)
            assert led.match(rid, prompt) == (kv if not led.stale and led.slot_kind is None else expected)

    def teardown(self) -> None:
        while self.queue:
            self.retire(1, False)
        for rid in list(self.live):
            self.release(rid)
        while self.readers:
            self.unpin()
        while self.transfers:
            self.finish(0, False)
        self.physical()
        self.led.flush()
        assert not self.led.stale and not partition(self.led)
        assert all(len(self.led.free[k]) == cap for k, cap in self.led.capacity.items())


TestLedger = LedgerMachine.TestCase
TestLedger.settings = settings(max_examples=150, stateful_step_count=55, deadline=None, derandomize=True)


@pytest.mark.parametrize("case", controls("PrefixLeases"))
def test_prefix_lease_trace(case: str) -> None:
    led = RadixLedger([PAGE, TRACK])
    led.set_capacity({KV: 8, TRACK.kind: 10})
    path = (1, 2, 3, 4)
    base = path[:2]
    node = seed(led, base)
    assert led.admit(1, path, 6, 1)
    transfer = None
    pins = []
    diverged = False
    for s in trace("PrefixLeases", case):
        op = s["op"]
        if op == "Copy":
            reservation = led.reserve(1, 4, 1)
            assert reservation and set(reservation.restore) == {TRACK.kind}
            led.retire(1)
        elif op == "Commit":
            led.commit(1, path)
        elif op == "End":
            led.release(1, 1, base)
        elif op == "Pin":
            ticket = led.lease(node)
            assert ticket
            pins.append(ticket)
        elif op == "Unpin":
            led.end_lease(pins.pop())
        elif op == "Begin":
            transfer = led.lease(node, 1, slot=True)
            assert transfer
        elif op in ("Restore", "Discard"):
            assert transfer
            if op == "Restore":
                led.graft(transfer, path)
            else:
                led.end_lease(transfer)
            transfer = None
        elif op in ("Drop", "Evict"):
            pages, states = (led.tree.evict_states(1) if op == "Drop" else led.tree.evict_pages(1))
            led.free[KV].extend(pages)
            led.free[TRACK.kind].extend(states)
        elif op == "Flush":
            led.flush()
        else:
            assert op in ("Hit", "Clear")
        nodes = partition(led)
        if not s["kv1"] and s["stale"]:
            # _flush_if_idle fuses the last unlock and Clear in one transition.
            assert not led.stale and not nodes
            if case == "mutant-NeverClear":
                diverged = True
            continue
        h = led.holdings.get(1)
        locks = [(nodes[k].kv_lock, nodes[k].state_lock) if k in nodes else (0, 0) for k in (base, path)]
        actual = (h.anchor.depth // 2 if h else 0, int(bool(h and h.restore_from)), led.stale,
                  sorted(len(k)//2 for k, v in nodes.items() if v.state is not None), *locks[0], *locks[1])
        expected = tuple(s[k] for k in ("anchor", "source", "stale", "resident", "kv1", "s1", "kv2", "s2"))
        if actual != expected:
            diverged = True
            break
    assert diverged == case.startswith("mutant-")
