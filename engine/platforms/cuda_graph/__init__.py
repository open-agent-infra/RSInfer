"""PyTorch CUDA graphs with one process-owned capture stream (TP1).

The kernels are ordinary PyTorch operations, not architecture-specific kernels.
Warm-up and capture must run while the worker is paused.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from typing import Any

import torch

from platforms.base import DeviceInfo, PlatformInfo, StaleGraph
from platforms.torch_eager import TorchEagerPlatform
from platforms.torch_eager.build import extension

_WEAK_REF_CPP = r"""
#include <torch/extension.h>

torch::Tensor weak_ref_tensor(const torch::Tensor& t) {
    TORCH_CHECK(t.is_cuda(), "weak_ref_tensor requires a CUDA tensor");
    return torch::from_blob(
        t.data_ptr(),
        t.sizes(),
        t.strides(),
        t.options()
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("weak_ref_tensor", &weak_ref_tensor);
}
"""


@cache
def _views() -> Any:
    return extension("rsinfer_graph_views", (), generated={"view.cpp": _WEAK_REF_CPP})


def weak_ref_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Non-owning output. The graph pool pins the address until the last graph closes."""
    if tensor.is_cuda and tensor.numel():
        return _views().weak_ref_tensor(tensor)
    return tensor


_descriptors: ContextVar[dict[int, object] | None] = ContextVar("graph_descriptors", default=None)
_capture: ContextVar[dict[int, torch.Tensor] | None] = ContextVar("graph_workspaces", default=None)


@contextmanager
def capture_storage(owners: dict[int, torch.Tensor], descriptors: dict[int, object] | None = None) -> Generator[None]:
    token = _capture.set(owners)
    lease = _descriptors.set(descriptors)
    try:
        yield
    finally:
        _descriptors.reset(lease)
        _capture.reset(token)


def pin_storage(*buffers: torch.Tensor) -> None:
    """A recorded address survives eager growth until the last graph using it is reset."""
    owners = _capture.get()
    if owners is not None:
        for tensor in buffers:
            owners[id(tensor)] = tensor


def capturing() -> bool:
    return _capture.get() is not None


def pin_descriptor(descriptor: object, backing: torch.Tensor) -> None:
    pin_storage(backing)
    leases = _descriptors.get()
    if leases is not None:
        leases[id(descriptor)] = descriptor


class CudaGraph:
    def __init__(self, closed: Callable[[], None], *, audit: bool) -> None:
        self.owners: dict[int, torch.Tensor] = {}
        self.descriptors: dict[int, object] = {}
        self.raw = torch.cuda.CUDAGraph(keep_graph=audit)
        self.ready = False
        self._closed: Callable[[], None] | None = closed

    def check(self) -> list[str]:
        return [] if self.ready else ["graph is not ready"]

    def replay(self) -> None:
        if not self.ready:
            raise StaleGraph("graph is not ready")
        self.raw.replay()

    def close(self) -> None:
        self.ready = False
        if self._closed is not None:
            closed, self._closed = self._closed, None
            self.raw.reset()
            self.descriptors.clear()
            self.owners.clear()
            closed()


class Recorder:
    """The graphs of one recorder share a memory pool, as SGLang's and vLLM's do: record the
    largest first and the others fit in what it took. They must not replay concurrently, and only
    a graph's outputs outlive the replay of another. PyTorch drops a pool with its last graph, so
    a recorder whose graphs are all closed starts a new one."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        self.epoch: Any = None
        self.stream = stream
        self.pool = torch.cuda.graph_pool_handle()
        self.open = 0
        """Graphs of this recorder not closed yet: those hold ``pool``."""

    @contextmanager
    def warmup(self) -> Generator[None]:
        current = torch.cuda.current_stream(self.stream.device)
        self.stream.wait_stream(current)
        try:
            with torch.cuda.stream(self.stream):
                yield
        finally:
            self.stream.synchronize()
            current.wait_stream(self.stream)

    def _closed(self) -> None:
        self.open -= 1
        if not self.open:
            self.pool = torch.cuda.graph_pool_handle()

    @contextmanager
    def capture(self) -> Generator[CudaGraph]:
        pool = self.pool if self.epoch is None else self.epoch.prepare()
        graph = CudaGraph(self._closed, audit=self.epoch is not None)
        self.open += 1
        with self.warmup():
            try:
                graph.raw.capture_begin(pool=pool)
                try:
                    with capture_storage(graph.owners, graph.descriptors):
                        yield graph
                finally:
                    graph.raw.capture_end()
                if self.epoch is not None:
                    self.epoch.audit(graph.raw, graph.owners.values())
                    graph.raw.instantiate()
                graph.ready = True
            except BaseException:
                graph.close()
                raise


class CudaGraphPlatform(TorchEagerPlatform):
    def __init__(self) -> None:
        super().__init__(cuda=True)
        self.capture_stream = torch.cuda.Stream(device=0)

    def devices(self) -> list[DeviceInfo]:
        return [DeviceInfo(d.index, d.name, d.total_bytes, [*d.capabilities, "cuda_graph"], d.multiprocessors)
                for d in super().devices()]

    def graph(self) -> Recorder:
        return Recorder(self.capture_stream)

    def info(self) -> PlatformInfo:
        return PlatformInfo("cuda_graph", super().info().versions)
