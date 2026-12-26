"""Address algebra and graph resource order, including failure at stream join."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast

from hypothesis import given, settings, strategies as st
import pytest
import torch

from platforms import cuda_graph as cuda
from platforms.base import GraphCaptureDenied, GuardedPlatform, StaleGraph
from platforms.fake import FakeOOM, FakePlatform
from platforms.torch_eager import DTYPES, TorchEagerPlatform


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 64), st.integers(-4, 68), st.integers(-1, 10),
       st.sampled_from(sorted(DTYPES)), st.integers(-2, 5))
def test_virtual_range_prefix_and_view_algebra(mapped: int, offset: int, n: int, dtype: str, delta: int) -> None:
    item = DTYPES[dtype].itemsize
    for p in (TorchEagerPlatform(), FakePlatform()):
        vr = p.reserve(64, 0)
        base = vr.base
        p.map(vr, 0, mapped)
        if n < 0 or offset < 0 or offset % item or offset+n*item > mapped:
            with pytest.raises(ValueError):
                vr.view(offset, (n,), dtype)
        else:
            b = vr.view(offset, (n,), dtype)
            assert b.addr == base+offset and b.nbytes == n*item
            if isinstance(p, TorchEagerPlatform) and n:
                t = p.tensor(b)
                assert t.data_ptr() == b.addr
                t.view(torch.uint8).fill_(33)
                assert p.tensor(vr.view(0, (mapped,), "u8"))[offset:offset+n*item].eq(33).all()
        if delta < 0 or mapped+delta > 64:
            with pytest.raises(ValueError):
                p.map(vr, mapped, delta)
            assert vr.mapped == mapped
        else:
            p.map(vr, mapped, delta)
            assert vr.mapped == mapped+delta
        assert base == vr.base


@pytest.mark.parametrize("factory", [FakePlatform, TorchEagerPlatform])
@pytest.mark.parametrize("dtype", sorted(DTYPES))
def test_byte_floor_shape_padding_and_free(factory: Any, dtype: str) -> None:
    p = factory()
    w = DTYPES[dtype].itemsize
    for n in {0, w-1, w, w+1, 3*w-1}:
        for shape in [None, (), (0,), (2, 3)]:
            b = p.alloc(n, 0, dtype=dtype, shape=shape)
            assert b.shape == ((n//w,) if shape is None else shape)
            assert b.nbytes == max(n, torch.Size(b.shape).numel()*w) and b.addr
            if isinstance(p, TorchEagerPlatform):
                t = p.tensor(b)
                assert t.untyped_storage().nbytes() >= b.nbytes
                assert t.untyped_storage().data_ptr() == b.addr
                assert t.shape == b.shape and t.dtype == DTYPES[dtype]
            p.free(b)
            with pytest.raises(RuntimeError):
                p.free(b)


def test_freeing_a_view_cannot_refund_mapped_storage() -> None:
    p = FakePlatform(total_bytes=8)
    vr = p.reserve(16, 0)
    p.map(vr, 0, 8)
    alias = vr.view(0, (8,), "u8")
    p.free(vr.view(0, (2,), "i32"))
    alias.write()
    assert p.used() == vr.mapped == 8
    with pytest.raises(FakeOOM):
        p.map(vr, 8, 1)


def test_empty_buffer_replacement_stales_handle() -> None:
    p = FakePlatform()
    handle = p.handle("empty", p.alloc(0, 0))
    with p.graph().capture() as graph:
        p.launch("x", [handle])
    old = handle.buffer
    handle.buffer = p.alloc(0, 0)
    p.free(old)
    with pytest.raises(StaleGraph):
        graph.replay()


def test_guarded_capture_does_not_publish_an_incomplete_fake_graph() -> None:
    p = FakePlatform()
    with pytest.raises(GraphCaptureDenied):
        GuardedPlatform(p, may_capture=False, who="worker").graph()
    guard = GuardedPlatform(p, may_capture=True, who="plan")
    partial = []
    with pytest.raises(ValueError):
        with guard.graph().capture() as graph:
            p.launch("x")
            partial.append(graph)
            raise ValueError("failure in capture")
    with pytest.raises(StaleGraph):
        partial[0].replay()
    with guard.graph().capture() as graph:
        p.launch("ok")
        with pytest.raises(StaleGraph):
            graph.replay()
    graph.replay()
    assert p.kernels["ok"].calls == 1


class Stream:
    device = 0

    def __init__(self, events: list[str], fault: str) -> None:
        self.events = events
        self.fault = fault

    def fire(self, op: str) -> None:
        self.events.append(op)
        if op == self.fault:
            self.fault = ""
            raise RuntimeError(op)

    def wait_stream(self, other: Any) -> None:
        self.fire("wait")

    def synchronize(self) -> None:
        self.fire("join")


def recorder(monkeypatch: pytest.MonkeyPatch, events: list[str], failure: str = "") -> cuda.Recorder:
    stream = Stream(events, failure)

    class Raw:
        def __init__(self, **kw: Any) -> None:
            pass

        def capture_begin(self, **kw: Any) -> None:
            stream.fire("begin")

        def capture_end(self) -> None:
            stream.fire("end")

        def replay(self) -> None:
            stream.fire("replay")

        def reset(self) -> None:
            stream.fire("reset")

        def instantiate(self) -> None:
            stream.fire("instantiate")

    fake: Any = SimpleNamespace(CUDAGraph=Raw, current_stream=lambda _: stream, stream=lambda _: nullcontext(),
                                graph_pool_handle=object)
    monkeypatch.setattr(cuda, "torch", SimpleNamespace(cuda=fake))
    r = cuda.Recorder(cast(Any, stream))
    r.epoch = SimpleNamespace(prepare=lambda: r.pool, audit=lambda *_: stream.fire("audit"))
    return r


@pytest.mark.parametrize("failure", ["wait", "begin", "body", "end", "audit", "instantiate", "join"])
def test_every_failed_capture_returns_the_pool_reference(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    events: list[str] = []
    rec = recorder(monkeypatch, events, failure)
    original = rec.pool
    captured = []
    with pytest.raises(RuntimeError, match=failure):
        with rec.capture() as g:
            captured.append(g)
            cuda.pin_descriptor(object(), torch.ones(2))
            if failure == "body":
                raise RuntimeError("body")
    assert rec.open == 0 and not cuda.capturing()
    assert rec.pool is not original and events.count("reset") == 1
    if captured:
        assert captured[0].check() and not captured[0].owners and not captured[0].descriptors
        with pytest.raises(StaleGraph):
            captured[0].replay()


def test_reset_failure_keeps_storage_and_can_retry_quiescent_close(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    rec = recorder(monkeypatch, events, "reset")
    initial = rec.pool
    backing = torch.ones(1)
    desc = object()
    with rec.capture() as first:
        assert cuda.capturing()
        cuda.pin_descriptor(desc, backing)
        with pytest.raises(StaleGraph):
            first.replay()
    first.replay()
    with rec.capture() as second:
        cuda.pin_storage(backing)
    assert events[:8] == ["wait", "begin", "end", "audit", "instantiate", "join", "wait", "replay"]
    assert rec.open == 2
    with pytest.raises(RuntimeError, match="reset"):
        first.close()
    assert id(backing) in first.owners and id(desc) in first.descriptors
    assert first.check() and rec.open == 2
    first.close()
    first.close()
    assert not first.owners and not first.descriptors and rec.open == 1 and rec.pool is initial
    second.close()
    assert rec.open == 0 and rec.pool is not initial
    assert events.count("reset") == 3


def test_nested_capture_storage_scopes_release_in_reverse_order() -> None:
    a, b = torch.ones(1), torch.zeros(2)
    outer: dict[int, torch.Tensor] = {}
    inner: dict[int, torch.Tensor] = {}
    with cuda.capture_storage(outer):
        cuda.pin_storage(a, a)
        with pytest.raises(RuntimeError):
            with cuda.capture_storage(inner):
                cuda.pin_storage(b)
                raise RuntimeError
        cuda.pin_storage(a)
    assert outer == {id(a): a} and inner == {id(b): b} and not cuda.capturing()
