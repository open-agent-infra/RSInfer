"""A flat page dictionary oracle for the compressed radix representation."""
from __future__ import annotations

from collections import Counter
from itertools import chain

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule
import pytest

from core.state.alloc.radix import Node, RadixTree
from tests.framework.formal.plane import flatten

type Key = tuple[int, ...]
PATH = st.lists(st.integers(0, 2), min_size=1, max_size=5).map(tuple)


def tokens(key: Key) -> tuple[int, ...]:
    # Adjacent pages often agree except at their very last token.
    return tuple(chain.from_iterable((42, x) for x in key))


def path(key: Key) -> list[Key]:
    return [key[:i] for i in range(1, len(key)+1)]


def below(parent: Key, child: Key) -> bool:
    return child[:len(parent)] == parent


class TreeMachine(RuleBasedStateMachine):
    """Full token prefixes are keys. Branching, path locks and eviction order are derived."""

    @initialize(cap=st.sampled_from([-1, 1, 2]))
    def create(self, cap: int) -> None:
        self.tree = RadixTree(2, cap)
        self.cap = cap
        self.tick = 0
        self.pages: dict[Key, int] = {}
        self.states: dict[Key, int] = {}
        self.edges: set[Key] = set()
        self.nodes: dict[Key, Node] = {}
        self.time: dict[Key, int] = {}
        self.locks: Counter[Key] = Counter()
        self.serial = 0

    def longest(self, key: Key, bank: dict[Key, int]) -> Key:
        return max((k for k in path(key) if k in bank), key=len, default=())

    def split(self, key: Key) -> Key:
        base = self.longest(key, self.pages)
        if base and base not in self.edges:
            old = min((k for k in self.edges if below(base, k)), key=len)
            self.time[base] = self.time[old]
            self.edges.add(base)
        return base

    def branches(self, k: Key) -> int:
        return sum(len(p) == len(k)+1 and below(k, p) for p in self.pages)

    def readers(self, k: Key) -> int:
        return sum(v for p, v in self.locks.items() if below(k, p))

    def cap_path(self, key: Key) -> list[int]:
        if self.cap < 0:
            return []
        holders = [p for p in path(key) if p in self.states]
        evict = [p for p in holders if p != key and self.branches(p) == 1 and not self.locks[p]]
        return [self.states.pop(p) for p in evict[:max(0, len(holders)-self.cap)]]

    def touch(self, k: Key) -> None:
        self.tick += 1
        for p in path(k):
            if p in self.edges:
                self.time[p] = self.tick

    @rule(key=PATH, checkpoint=st.booleans())
    def insert(self, key: Key, checkpoint: bool) -> None:
        self.serial += 1
        new = [self.serial * 10 + i for i in range(len(key))]
        state = self.serial if checkpoint else None
        existed = key in (self.states if checkpoint else self.edges)
        result = self.tree.insert(tokens(key), new, state)
        base = self.split(key)
        assert result.dups == set(range(len(base)))
        self.edges.add(key)
        self.touch(key)
        for p, page in zip(path(key), new, strict=True):
            self.pages.setdefault(p, page)
        assert result.state_existed == existed
        freed = []
        if state is not None and key not in self.states:
            self.states[key] = state
            freed = self.cap_path(key)
        assert self.tree.freed_states == freed
        self.tree.freed_states.clear()

    @rule(key=PATH)
    def read(self, key: Key) -> None:
        prompt = tokens(key) + (42,)
        hit = self.tree.match(prompt)
        assert hit.prefix == 2 * len(self.longest(key, self.states))
        assert hit.kv == 2 * len(self.longest(key, self.pages))
        assert self.tree.pages_to(hit.node) == [self.pages[p] for p in path(key[:hit.prefix//2])]
        self.tree.touch(hit.node)
        self.touch(key[:hit.prefix//2])

    @rule(key=PATH)
    def pin(self, key: Key) -> None:
        k = self.longest(key, self.states)
        if k:
            self.tree.lock(self.nodes[k])
            self.locks[k] += 1

    @precondition(lambda self: any(self.locks.values()))
    @rule(data=st.data())
    def unpin(self, data: st.DataObject) -> None:
        k = data.draw(st.sampled_from(sorted(k for k, v in self.locks.items() if v)))
        self.tree.unlock(self.nodes[k])
        self.locks[k] -= 1

    def drop(self, k: Key) -> list[int]:
        assert not self.readers(k) and not self.branches(k)
        self.edges.remove(k)
        parent = max((p for p in path(k) if p in self.edges), key=len, default=())
        return [self.pages.pop(p) for p in path(k)[len(parent):]]

    @rule(want=st.integers(0, 3))
    def state_pressure(self, want: int) -> None:
        scores = {k: self.time[k] for k in self.states if not self.locks[k]}
        pages, states = self.tree.evict_states(want)
        assert len(states) == min(want, len(scores))
        expected = []
        for state in states:
            k = next(p for p in self.states if self.states[p] == state)
            assert scores[k] == min(scores.values())
            del scores[k], self.states[k]
            if not self.readers(k) and not self.branches(k):
                expected.extend(self.drop(k))
        assert pages == expected

    @rule(want=st.integers(0, 4))
    def page_pressure(self, want: int) -> None:
        pages, states = self.tree.evict_pages(want)
        consumed, lost = [], []
        while len(consumed) < want:
            leaves = [k for k in self.edges if not self.readers(k) and not self.branches(k)]
            if not leaves:
                break
            first = pages[len(consumed)]
            chosen = next(k for k in leaves if below(next(p for p, v in self.pages.items() if v == first), k))
            assert self.time[chosen] == min(self.time[k] for k in leaves)
            consumed.extend(self.drop(chosen))
            if chosen in self.states:
                lost.append(self.states.pop(chosen))
        assert (pages, states) == (consumed, lost)

    @invariant()
    def compare(self) -> None:
        self.nodes = {k[1::2]: node for k, node in flatten(self.tree).items()}
        assert self.nodes.keys() == self.edges
        for k, node in self.nodes.items():
            assert (node.state, node.kv_lock, node.state_lock) == (self.states.get(k), self.readers(k), self.locks[k])
            assert self.tree.pages_to(node) == [self.pages[p] for p in path(k)]
            assert node.access == self.time[k]
            assert self.tree.match(tokens(k)).prefix == 2 * len(self.longest(k, self.states))
        a, b = self.tree.held()
        assert sorted(a) == sorted(self.pages.values()) and sorted(b) == sorted(self.states.values())


TestTree = TreeMachine.TestCase
TestTree.settings = settings(max_examples=120, stateful_step_count=55, deadline=None, derandomize=True)


@pytest.mark.covers(edges=("state",), kinds=("state",))
def test_paged_only_split_preserves_a_locked_descendant() -> None:
    tree = RadixTree(2, require_state=False)
    leaf = tree.insert([1, 2, 3, 4, 5, 6], [4, 5, 6]).node
    tree.lock(leaf)
    assert tree.match([1, 2, 3, 4, 7]).kv == 4
    mid = tree.split_at(tree.root, [1, 2, 3, 4], 4)
    assert tree.pages_to(mid) == [4, 5] and mid.kv_lock == leaf.kv_lock == 1
    assert mid.state_lock == leaf.state_lock == 0
    assert tree.evict_pages(3) == ([], [])
    tree.unlock(leaf)
    assert tree.evict_pages(3) == ([6, 4, 5], [])
    assert not mid.alive and not leaf.alive
