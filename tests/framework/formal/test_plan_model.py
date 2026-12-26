"""Admission, revocation, single-use backend metadata and graph padding proofs."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from hypothesis import given, settings, strategies as st
import msgspec
import pytest
import torch

from core.common.ids import InstanceId, UnitId
from core.contracts.plan import PlanKey
from core.kernels.dispatch import Binding
from core.plan import graph as g
from core.plan.unit import Plans
from executors.pytorch.spec import view
from executors.pytorch.unit import PyTorchExecutor
from platforms.base import StaleGraph
from tests.framework.formal.replay import controls, trace
from tests.framework.support import PROC
from unit.runtime.proxy import Provision, ServiceProxy

CPU = torch.device("cpu")


@given(st.integers(1, 200), st.booleans(), st.integers(-2, 215), st.integers(1, 150))
@settings(deadline=None, max_examples=125)
def test_bucket_policy_and_smallest_admissible_graph(rows: int, fixed: bool, hint: int, n: int) -> None:
    limit = min(rows, 8 if fixed else 64)
    if fixed:
        policy = [b for b in range(1, limit+1) if b & (b-1) == 0]
    else:
        policy = [b for b in range(1, limit+1) if b in (1, 2, 4, 12, limit) or b % 8 == 0]
    assert g.buckets("auto", [], rows, 1, fixed) == policy
    if policy[-1] < rows:
        with pytest.raises(ValueError):
            g.buckets("required", [], rows, 1, fixed)
    explicit = sorted(set([*policy, rows]), reverse=True)
    assert g.buckets("required", explicit, rows, 1, fixed) == explicit[::-1]
    p: Any = Plans(object(), [])
    p.graphs = {i: i for i in explicit}
    p.deps = g.Dependencies([], [], Binding())
    plan = msgspec.structs.replace(view(range(n), [1]*n, [0]*n, "decode"), bucket=hint)
    executor = PyTorchExecutor.__new__(PyTorchExecutor)
    executor.plans = p
    result, eager = executor._plans(plan)
    expected = next((b for b in sorted(explicit) if b >= n), None)
    assert result == (expected or eager)
    p.required = True
    if expected is None:
        with pytest.raises(StaleGraph):
            executor._plans(plan)


@pytest.mark.parametrize("values", [[0], [-1], [1, 1], [True], [4]])
def test_invalid_bucket_values(values: list[int]) -> None:
    with pytest.raises(ValueError):
        g.buckets("auto", values, 3, 1, False)


@pytest.mark.parametrize("change", ["revoke", "generation", "version", "removed", "freed"])
def test_address_generation_and_code_dependency_are_independent(change: str) -> None:
    handle = Provision("x", InstanceId(PROC, UnitId("x"), 2), object())
    current = SimpleNamespace(generation=0)
    binding = Binding()
    missing = False

    def get() -> Any:
        if missing:
            raise (KeyError if change == "removed" else RuntimeError)
        return current

    deps = g.Dependencies([ServiceProxy(handle)], [get], binding)
    p: Any = Plans(object(), [])
    p.deps = deps
    p.graphs = {4: object()}
    p.idle_graph = SimpleNamespace(replay=lambda: None)
    assert p.buckets("decode") == [4]
    if change == "revoke":
        handle.revoked = True
    elif change == "generation":
        current.generation += 1
    elif change == "version":
        binding.version += 1
    else:
        missing = True
    assert not deps.valid() and not p.buckets("decode") and not p.replay_idle()


def service(log: list[str]) -> Any:
    def record(kind: str) -> Any:
        def run(*a: Any, **kw: Any) -> Any:
            log.append(kind)
            return kind, kind
        return run

    backend = SimpleNamespace(prepare=record("prepare"), release_graphs=record("release"))
    plans: Any = Plans(SimpleNamespace(forward_hidden=record("prefill"), draft_forward=record("eager")),
                       [cast(Any, backend)], draft_backends=[cast(Any, backend)])
    extension = SimpleNamespace(run=record("extend"), run_fast=record("fast"))
    plans.idle_graph = SimpleNamespace(replay=record("idle"), close=record("close"))
    plans.verify_graphs = {4: SimpleNamespace(size=4, steps=2, run=record("verify"), run_dev=record("verify-dev"),
                                             extend=extension, greedy_in_graph=False, close=record("close"))}
    plans.draft_chain_graphs = {4: SimpleNamespace(run_dev=record("chain"), close=record("close"))}
    plans.draft_graphs = {4: SimpleNamespace(run_dev=record("device"), close=record("close"))}
    plans.deps = g.Dependencies([], [], Binding())
    return plans


@pytest.mark.parametrize("interrupt", ["idle", "lookup", "prefill", "draft", "chain", "device", "error"])
def test_verify_extension_cannot_consume_overwritten_layout(interrupt: str) -> None:
    log: list[str] = []
    p = service(log)
    x = torch.arange(2)
    batch = object()
    verify = view([1], [2], [3], "decode", 2)
    prefill = view([1], [2], [3], "prefill")
    p.verify(batch, verify, x, x)
    assert p.replayed is not None
    if interrupt == "idle":
        assert p.replay_idle()
    elif interrupt == "lookup":
        p.get(PlanKey("decode", 0))
    elif interrupt == "prefill":
        p.prefill_hidden(batch, prefill, x, x, x)
    elif interrupt == "draft":
        p.draft(batch, prefill, x, x, x, x)
    elif interrupt == "error":
        p.eager.model.forward_hidden = lambda *_: 1/0
        with pytest.raises(ZeroDivisionError):
            p.prefill_hidden(batch, prefill, x, x, x)
    elif interrupt == "chain":
        p.draft_chain_dev(batch, 1, x, x)
    else:
        p.draft_decode_dev(batch, 1, x, x, x, x)
    assert p.draft_extend_fast(1, x, x) is None
    assert "fast" not in log
    p.draft(batch, verify, x, x, x, x)
    assert log[-1] == "eager"


@pytest.mark.parametrize("device", [False, True])
def test_failed_verify_output_cannot_publish_extension(device: bool) -> None:
    log: list[str] = []
    p = service(log)
    x = torch.arange(2)
    graph = p.verify_graphs[4]
    graph.greedy_in_graph = True
    graph.run = graph.run_dev = lambda *_: (x, x)
    graph.final_hidden = x
    p.eager.model.logits_from_hidden = lambda *_: 1/0
    with pytest.raises(ZeroDivisionError):
        if device:
            p.verify_dev(object(), [0], x, x, [0], x, x)
        else:
            p.verify(object(), view([0], [2], [0], "decode", 2), x, x)
    assert p.draft_extend_fast(1, x, x) is None and "fast" not in log


@pytest.mark.parametrize("interrupt", ["idle", "chain", "device"])
def test_overwritten_prefill_layout_is_not_reused(interrupt: str) -> None:
    log: list[str] = []
    p = service(log)
    batch, x = object(), torch.arange(2)
    pre = view([1], [2], [0], "prefill")
    p.prefill_hidden(batch, pre, x, x, x)
    if interrupt == "idle":
        assert p.replay_idle()
    elif interrupt == "chain":
        assert p.draft_chain_dev(batch, 1, x, x)
    else:
        assert p.draft_decode_dev(batch, 1, x, x, x, x)
    p.draft(batch, pre, x, x, x, x)
    assert log[-2:] == ["prepare", "eager"]


@pytest.mark.parametrize("case", controls("ReplayTicket"))
def test_ticket_projection(case: str) -> None:
    log: list[str] = []
    p = service(log)
    batch = object()
    x = torch.arange(2)
    verify = view([1], [2], [0], "decode", 2)
    pre = view([1], [2], [0], "prefill")
    diverged = False
    for s in trace("ReplayTicket", case):
        op = s["op"]
        used = False
        before = len(log)
        if op == "verify":
            p.verify(batch, verify, x, x)
        elif op == "prefill":
            p.prefill_hidden(batch, pre, x, x, x)
        elif op == "reuse":
            other = pre if s["same"] else msgspec.structs.replace(pre)
            p.draft(batch, other, x, x, x, x)
            used = "prepare" not in log[before:]
        elif op == "extend":
            used = p.draft_extend_fast(1, x, x) is not None
        elif op == "close":
            p.close()
        elif op == "idle":
            p.replay_idle()
        elif op == "lookup":
            p.get(PlanKey("decode", 0))
        elif op == "draft":
            p.draft(batch, view([1], [1], [0], "decode"), x, x, x, x)
        elif op in ("fail", "failedVerify"):
            forward = p.eager.model.forward_hidden
            p.eager.model.forward_hidden = lambda *_: 1/0
            if op == "failedVerify" and p.verify_graphs:
                graph = p.verify_graphs[4]
                graph.greedy_in_graph = True
                graph.final_hidden = x
                orig = graph.run
                graph.run = lambda *_: (x, x)
                p.eager.model.logits_from_hidden = lambda *_: 1/0
                with pytest.raises(ZeroDivisionError):
                    p.verify(batch, verify, x, x)
                graph.greedy_in_graph = False
                graph.run = orig
            else:
                with pytest.raises(ZeroDivisionError):
                    p.prefill_hidden(batch, pre, x, x, x)
            p.eager.model.forward_hidden = forward
        else:
            assert op == "init"
        actual = (p.replayed is not None, p._prepared_prefill is not None, used, "verify" in log[before:])
        if actual != (s["ticket"] == "verify", s["ticket"] == "prefill", s["reused"], s["graph"]):
            diverged = True
            break
    assert diverged == case.startswith("mutant-")


@pytest.mark.parametrize("same_batch,same_plan", [(True, True), (False, True), (True, False)])
def test_prefill_ticket_is_identity_scoped_and_single_use(same_batch: bool, same_plan: bool) -> None:
    log: list[str] = []
    p = service(log)
    batch, x = object(), torch.arange(2)
    pre = view([1], [2], [0], "prefill")
    p.prefill_hidden(batch, pre, x, x, x)
    p.draft(batch if same_batch else object(), pre if same_plan else msgspec.structs.replace(pre), x, x, x, x)
    p.draft(batch, pre, x, x, x, x)
    assert log.count("prepare") == 3 - int(same_batch and same_plan)


def backend(prepare: Any) -> Any:
    return SimpleNamespace(prepare=prepare, prepare_draft_graph_dev=prepare, prepare_verify_graph_dev=prepare,
                           can_prepare_spec_dev=prepare, supports_draft_chain_dev=prepare,
                           prepare_draft_chain_dev=prepare, draft_graph_layout=lambda _: None)


def graph(kind: str) -> Any:
    verify = g.VerifyGraphPlan(4, 2, CPU, [])
    if kind == "decode":
        instance: Any = g.GraphPlan(4, CPU, [])
    elif kind.startswith("verify"):
        instance = verify
    elif kind == "extend":
        instance = g.DraftExtendGraphPlan(verify, [])
    elif kind == "chain":
        instance = g.DraftChainGraphPlan(4, 3, CPU, [backend(lambda *_: True)])
    else:
        instance = g.DraftGraphPlan(4, 1, torch.float32, CPU, [])
    instance.graph = SimpleNamespace(replay=lambda: None)
    instance.output = torch.ones(4) if kind == "decode" else (torch.ones(8), torch.ones(8))
    return instance


def run(instance: Any, kind: str, n: int, *, fault: bool = False, alias: bool = False) -> None:
    if n == 0:
        if kind == "extend":
            instance.run_padding()
        else:
            instance.run_padding(None)
        return
    k = 2 if kind.startswith("verify") or kind == "extend" else 1
    req = view(range(n), [k]*n, [0]*n, "decode", 2 if k == 2 else 0)
    src = instance.starts if kind == "chain" else instance.inputs
    ids = src[:n*k].fill_(7) if alias else torch.full((n*k,), 7)
    pos = torch.full((n*k+int(fault),), 5)
    if kind == "decode":
        instance.run(None, req, ids, pos, pos)
    elif kind == "verify":
        instance.run(None, req, ids, pos)
    elif kind == "verify_dev":
        instance.run_dev(None, range(n), ids, pos, [], ids, pos)
    elif kind == "draft":
        instance.run(None, req, ids, pos, torch.ones(n, 1))
    elif kind == "draft_dev":
        instance.run_dev(None, n, ids, ids, pos, torch.ones(n, 1))
    elif kind == "chain":
        instance.run_dev(None, n, ids, ids)
    else:
        instance.run_fast(n, ids, torch.ones(n+int(fault), dtype=torch.long))


def assert_padding(obj: Any, kind: str, n: int) -> None:
    stride = 2 if kind.startswith("verify") or kind == "extend" else 1
    first = obj.starts if kind == "chain" else obj.inputs
    assert first.tolist() == [7]*(n*stride) + [0]*((4-n)*stride)
    if kind == "extend":
        assert torch.equal(obj.last_index[n:], obj.first[n:])
    elif kind != "chain":
        assert not obj.positions[n*stride:].count_nonzero()
    if kind.startswith("draft"):
        assert not obj.hidden[n:].count_nonzero()
    if kind.startswith("verify"):
        assert obj._dirty_tokens == n*stride
    elif kind != "decode":
        assert obj._dirty_from == n


KINDS = ["verify", "verify_dev", "draft", "draft_dev", "extend"]


@pytest.mark.parametrize("kind", [*KINDS, "decode"])
def test_partial_copy_then_smaller_replay(kind: str) -> None:
    obj = graph(kind)
    run(obj, kind, 1)
    with pytest.raises(RuntimeError):
        run(obj, kind, 4, fault=True)
    run(obj, kind, 2)
    assert_padding(obj, kind, 2)


@pytest.mark.parametrize("kind", KINDS + ["chain"])
@settings(max_examples=24, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 4), st.booleans()), min_size=2, max_size=14))
def test_shrink_grow_padding_and_zero_copy(kind: str, schedule: list[tuple[int, bool]]) -> None:
    obj = graph(kind)
    for n, alias in schedule:
        run(obj, kind, n, alias=alias)
        assert_padding(obj, kind, n)


@pytest.mark.parametrize("kind", ["verify", "verify_dev", "draft", "draft_dev", "chain"])
def test_in_place_input_is_dirty_if_preparation_raises(kind: str) -> None:
    obj = graph(kind)
    run(obj, kind, 1)

    def fail(*args: Any) -> None:
        raise RuntimeError("metadata")

    obj.backends = [backend(fail)]
    with pytest.raises(RuntimeError, match="metadata"):
        run(obj, kind, 4, alias=True)
    obj.backends = [backend(lambda *_: True)]
    run(obj, kind, 2)
    assert_padding(obj, kind, 2)


@pytest.mark.parametrize("kind", ["verify_dev", "draft_dev", "chain"])
def test_in_place_input_is_dirty_if_preparation_declines(kind: str) -> None:
    obj = graph(kind)
    run(obj, kind, 1)
    obj.backends = [backend(lambda *_: False)]
    obj.graph.replay = lambda: pytest.fail("backend declined the plan")
    run(obj, kind, 4, alias=True)
    obj.backends = [backend(lambda *_: True)]
    obj.graph.replay = lambda: None
    run(obj, kind, 2)
    assert_padding(obj, kind, 2)


@pytest.mark.parametrize("case", controls("DirtyTail"))
def test_dirty_trace_on_each_copy_path(case: str) -> None:
    for kind in KINDS:
        obj = graph(kind)
        for s in trace("DirtyTail", case):
            n = s["width"]
            if s["op"] == "failure" and n:
                with pytest.raises(RuntimeError):
                    run(obj, kind, n, fault=True)
                # On a terminal counterexample exercise the first subsequent padding lane too.
                if case == "mutant-OldBound":
                    run(obj, kind, 0)
                    assert_padding(obj, kind, 0)
            elif s["op"] == "replay":
                run(obj, kind, n)
                assert_padding(obj, kind, n)


@pytest.mark.parametrize("kind", KINDS + ["chain"])
def test_zero_copy_and_tail_clear_width(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    obj = graph(kind)
    first = obj.starts if kind == "chain" else obj.inputs
    address = first.data_ptr()
    events: list[tuple[str, int]] = []
    copy = torch.Tensor.copy_
    zero = torch.Tensor.zero_

    def observe_copy(dst: torch.Tensor, *args: Any, **kw: Any) -> torch.Tensor:
        if dst.data_ptr() == address:
            events.append(("copy", dst.numel()))
        return copy(dst, *args, **kw)

    def observe_zero(dst: torch.Tensor) -> torch.Tensor:
        if dst.untyped_storage().data_ptr() == address:
            events.append(("zero", dst.numel()))
        return zero(dst)

    monkeypatch.setattr(torch.Tensor, "copy_", observe_copy)
    monkeypatch.setattr(torch.Tensor, "zero_", observe_zero)
    for n in [4, 2, 2, 3, 2, 0, 0, 1]:
        run(obj, kind, n, alias=True)
    stride = first.numel()//4
    assert events == [("zero", 2*stride), ("zero", stride), ("zero", 2*stride)]
    run(obj, kind, 4)
    assert events[-1] == ("copy", stride*4)
