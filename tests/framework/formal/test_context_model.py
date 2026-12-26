"""Refine staged configuration and cross-generation retirement down to hook/close order."""
from __future__ import annotations

from collections.abc import Callable

import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from core.common.ids import InstanceId, UnitId
from core.common.manifest import ConfigKeyDecl
from core.common.result import Failed
from core.context.config import ConfigStore
from core.context.resources import ResourceKind, Resources
from tests.framework.formal.replay import trace
from tests.framework.support import PROC

OWNER = UnitId("owner")
KEYS = ("x", "y")


def generation(n: int) -> InstanceId:
    return InstanceId(PROC, OWNER, n)


class ConfigMachine(RuleBasedStateMachine):
    """Hooks must see one complete snapshot, including on reverse application."""

    def __init__(self) -> None:
        super().__init__()
        self.store = ConfigStore()
        self.live: dict[str, int] = {"x": 0, "y": 0}
        self.staged: dict[str, int] = {}
        self.undo: dict[str, int] = {}
        self.calls: list[tuple[int, int]] = []
        for key in KEYS:
            self.store.declare(key, OWNER, ConfigKeyDecl("int", 0, "live")).unwrap()
            self.store.add_hook(key, generation(1), lambda v: self.calls.append(self.values()))

    def values(self) -> tuple[int, int]:
        return self.store.value("x"), self.store.value("y")

    @rule(x=st.integers(-2, 2), y=st.integers(-2, 2))
    def stage(self, x: int, y: int) -> None:
        candidate = {"x": x, "y": y}
        self.staged = {k: v for k, v in candidate.items() if self.live[k] != v}
        assert self.store.stage(candidate).unwrap() == self.staged

    @rule()
    def reject(self) -> None:
        assert isinstance(self.store.stage({"x": 7, "y": True}), Failed)
        assert isinstance(self.store.apply({"x": 7, "missing": 3}), Failed)

    @rule()
    def discard(self) -> None:
        self.store.discard_staged()
        self.staged.clear()

    @rule()
    def commit(self) -> None:
        self.undo = self.live.copy()
        self.live.update(self.staged)
        result = self.store.commit()
        assert result.changed == self.staged and not result.hook_failures
        assert self.calls == [(self.live["x"], self.live["y"])] * len(self.staged)
        self.staged.clear()
        self.calls.clear()

    @rule()
    def rollback(self) -> None:
        self.staged = {k: v for k, v in self.undo.items() if self.live[k] != v}
        self.store.stage(self.undo).unwrap()
        self.commit()

    @invariant()
    def visible(self) -> None:
        assert self.values() == (self.live["x"], self.live["y"])
        assert not self.calls


TestConfig = ConfigMachine.TestCase
TestConfig.settings = settings(max_examples=60, stateful_step_count=35, deadline=None)


@pytest.mark.covers(edges=("state",), kinds=("framework",))
@pytest.mark.parametrize("case", ["witness-NeverHandoff", "witness-NeverReverse", "mutant-ReleaseSuccessor"])
def test_stale_release_cannot_retire_the_winner(case: str) -> None:
    states = trace("Resources", case)
    resources = Resources(None)
    closed: list[object] = []

    def claim(n: int, layout: int) -> tuple[object, Callable[[], None]]:
        obj, release = resources.retain(generation(n), "table", layout, object, closed.append, ResourceKind.BACKING)
        assert release is not None
        return obj, release

    first, release = claim(1, 1)
    undo = release
    for s in states[1:]:
        if s["op"] == "Release":
            resources.begin(1)
            release()
        elif s["op"] == "Transfer":
            candidate, undo = claim(2, 1 if s["reuse"] else 2)
            assert (candidate is first) == s["reuse"]
        elif s["op"] == "LateRelease":
            release()
            assert resources.held_by(generation(2)) == ["lease:table"]
        elif s["op"] == "Decision":
            if s["rollback"]:
                undo()
                winner, undo = claim(3, 1)
                assert winner is first
            resources.finish(1)
        else:
            assert s["op"] == "Retire"
    assert first not in closed
    if resources.pending is not None:
        resources.finish(1)
    undo()
    assert closed.count(first) == 1


@pytest.mark.parametrize("kind", list(ResourceKind))
def test_repeated_claims_must_preserve_retirement_kind(kind: ResourceKind) -> None:
    r = Resources(None)
    token, release = r.retain(generation(1), "same", 0, object, lambda _: None, kind)
    assert release is not None
    again, duplicate = r.retain(generation(1), "same", 0, object, lambda _: None, kind)
    assert token is again and duplicate is None
    other = ResourceKind((kind.value + 1) % len(ResourceKind))
    with pytest.raises(RuntimeError, match="incompatible"):
        r.retain(generation(1), "same", 0, object, lambda _: None, other)
    release()


@settings(max_examples=100, deadline=None)
@given(st.lists(st.sampled_from(list(ResourceKind)), min_size=1, max_size=10),
       st.one_of(st.none(), st.integers(0, 9)), st.booleans())
def test_retirement_is_an_ordered_prefix_even_on_failure(kinds: list[ResourceKind], failure: int | None,
                                                         reverse_release: bool) -> None:
    resources = Resources(None)
    attempted: list[int] = []
    releases: list[Callable[[], None]] = []

    def close(i: int) -> None:
        attempted.append(i)
        if i == failure:
            raise OSError("injected deregistration failure")

    for i, kind in enumerate(kinds):
        _, release = resources.retain(generation(1), str(i), 0, lambda: i, close, kind)
        assert release is not None
        releases.append(release)
    resources.begin(7)
    for release in (reversed(releases) if reverse_release else releases):
        release()
    assert not attempted
    with pytest.raises(RuntimeError):
        resources.finish(8)
    expected = [i for kind in (ResourceKind.GRAPH, ResourceKind.DESCRIPTOR, ResourceKind.HANDLE, ResourceKind.BACKING)
                for i in reversed(range(len(kinds))) if kinds[i] == kind]
    if failure in expected:
        with pytest.raises(OSError):
            resources.finish(7)
        assert resources.pending == 7 and attempted == expected[:expected.index(failure) + 1]
        with pytest.raises(RuntimeError):
            resources.begin(8)
    else:
        resources.finish(7)
        assert resources.pending is None and attempted == expected
