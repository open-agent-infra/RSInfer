"""Weight reconciliation, physical/logical counters and real checkpoint rollback."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule
import pytest
import safetensors.torch
import torch

from core.contracts.model import WeightDecl
from core.kernels.dispatch import Binding
from core.plan.graph import Dependencies
from core.state.weights.unit import Refit, WeightStore
from platforms.torch_eager import DTYPES, TorchEagerPlatform
from tests.framework.formal.replay import controls, trace


class Reconcile(RuleBasedStateMachine):
    @initialize(asleep=st.booleans())
    def setup(self, asleep: bool) -> None:
        self.s = WeightStore(TorchEagerPlatform(), "", 37, asleep=asleep)
        self.decls: dict[str, WeightDecl] = {}
        self.fills = 0
        self.loaded: set[str] = set()
        self.generation = 0

    @rule(names=st.dictionaries(st.sampled_from(["a", "b", "draft.c"]), st.integers(0, 3)))
    def declare(self, names: dict[str, int]) -> None:
        decls = {k: WeightDecl(k, (v,), "f32" if v % 2 else "i32") for k, v in names.items()}
        old = dict(self.s.buffers_)
        self.s.declare(list(decls.values()))
        if self.decls != decls:
            self.loaded.clear()
            if self.decls or self.generation:
                self.generation += 1
        for key, buf in old.items():
            if decls.get(key) == self.decls[key]:
                assert buf is self.s.buffers_[key]
            else:
                assert buf.data is None
        self.decls = decls

    @rule()
    def load(self) -> None:
        self.s.load()
        if not self.s.asleep and self.loaded != set(self.decls):
            self.loaded = set(self.decls)
            self.fills += 1

    @rule()
    def duplicate(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            self.s.declare([WeightDecl("a", (1,)), WeightDecl("a", (2,))])

    @invariant()
    def projection(self) -> None:
        s = self.s
        assert s.decls == self.decls and set(s.tensors) == set(self.decls)
        assert s.filled == self.loaded and s.fills == s.loads == self.fills
        assert s.generation == self.generation
        assert set(s.buffers_) == (set() if s.asleep else set(self.decls))
        assert set(s.bind("draft.").buffers()) == ({"c"} if "draft.c" in self.decls else set())
        for name, tensor in s.tensors.items():
            assert tensor.shape == s.decls[name].shape and tensor.dtype == DTYPES[s.decls[name].format]
            assert tensor.is_meta == s.asleep
        if s.asleep:
            assert not s.content_digest and not s.version

    def teardown(self) -> None:
        view = self.s.bind("")
        self.s.free()
        assert view.generation == self.generation+1 and not view.buffers()


TestDeclarations = Reconcile.TestCase
TestDeclarations.settings = settings(max_examples=75, stateful_step_count=28, deadline=None, derandomize=True)


@pytest.mark.parametrize("dtype", sorted(DTYPES))
def test_asleep_declarations_are_shape_only_for_each_platform_dtype(dtype: str) -> None:
    s = WeightStore(TorchEagerPlatform(), "unused", 99, asleep=True)
    s.declare([WeightDecl("m", (2, 3), dtype)])
    s.load()
    t = s.tensors["m"]
    assert t.is_meta and t.dtype == DTYPES[dtype] and tuple(t.shape) == (2, 3)
    assert not s.filled and not s.buffers_ and not s.version and not s.content_digest
    with pytest.raises(RuntimeError, match="asleep"):
        s.fill("")
    with pytest.raises(RuntimeError, match="asleep"):
        Refit(s).prepare({})


def test_empty_layout_after_reconciliation_still_has_a_generation() -> None:
    s = WeightStore(TorchEagerPlatform(), "", 37)
    s.declare([WeightDecl("a", (1,))])
    s.declare([])
    guard = Dependencies([], [lambda: s.bind("")], Binding())
    s.declare([WeightDecl("b", (2,))])
    assert not guard.valid()


def save(path: Path, label: int) -> str:
    safetensors.torch.save_file({"float": torch.full((3,), float(label)),
                                 "draft.packed": torch.full((4,), label, dtype=torch.int32)}, str(path))
    return str(path)


@pytest.mark.parametrize("case", controls("Refit", witnesses_only=True))
def test_refit_trace_with_real_checkpoints(case: str, tmp_path: Path) -> None:
    states = trace("Refit", case)
    src = states[0]["source"]
    s = WeightStore(TorchEagerPlatform(), save(tmp_path / "old", 1) if src else "", 3, asleep=states[0]["asleep"])
    s.declare([WeightDecl("float", (3,), "f32"), WeightDecl("draft.packed", (4,), "i32")])
    partial = False

    def load(it: Any, tensors: Any) -> set[str]:
        raw = dict(it)
        tensors["draft.packed"].copy_(raw["draft.packed"])
        if partial:
            raise RuntimeError("interrupt after integer write")
        tensors["float"].copy_(raw["float"])
        return set(tensors)

    s.register(load)
    s.load()
    refit = Refit(s)
    path = save(tmp_path / "new", 2)
    if states[-1]["phase"] == "refused":
        with pytest.raises(RuntimeError, match="asleep"):
            refit.prepare({"path": path})
        assert not refit.previous and s.loads == s.fills == 0
        return
    previous = {k: v.clone() for k, v in s.tensors.items()}
    before = s.content_digest, s.content_digest_excluding(["draft."]), s.version
    addresses = {k: v.data_ptr() for k, v in s.tensors.items()}
    refit.prepare({"path": path})
    last = states[-1]
    if last["complete"]:
        refit.execute({})
        assert s.loads == s.fills == 2 and s.content_digest != before[0]
    else:
        partial = True
        with pytest.raises(RuntimeError, match="interrupt"):
            refit.execute({})
        assert not s.filled and s.loads == s.fills == 1
        partial = False
    if last["decision"] == "abort":
        refit.abort()
        refit.abort()
        assert (s.content_digest, s.content_digest_excluding(["draft."]), s.version) == before
        assert all(torch.equal(t, s.tensors[k]) for k, t in previous.items())
    else:
        refit.commit()
        refit.abort()
        assert all(t.eq(2).all() for t in s.tensors.values())
    assert (s.loads, s.fills, s.generation) == (last["loads"], last["fills"], last["generation"])
    assert {k: v.data_ptr() for k, v in s.tensors.items()} == addresses
    s.free()
