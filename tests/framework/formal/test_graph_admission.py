"""Exercise public graph admission and rollback with real CPU buffers and service proxies."""
from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from core.common.ids import InstanceId, UnitId
from core.kernels.unit import KernelCatalog
from core.plan.unit import Unit
from core.state.weights.unit import WeightStore
from platforms.torch_eager import TorchEagerPlatform
from tests.framework.support import PROC
from unit.runtime.proxy import Provision, ServiceProxy
from worker.batch.unit import PersistentBatch


class Recorder:
    def __init__(self, fail: int) -> None:
        self.fail = fail
        self.opened: list[int] = []
        self.closed: list[int] = []
        self.recording = False

    def warmup(self) -> Any:
        return nullcontext()

    @contextmanager
    def capture(self) -> Generator[Any]:
        slot = len(self.opened) + 1

        def replay() -> None:
            if slot == self.fail:
                raise MemoryError("capture replay failed")

        self.recording = True
        yield SimpleNamespace(replay=replay, close=lambda: self.closed.append(slot))
        self.recording = False

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        if self.recording:
            self.opened.append(len(tokens))
        return tokens.float()[:, None]


class Context:
    def __init__(self, fail: int) -> None:
        self.rec = Recorder(fail)
        self.detach: Any = None
        self.published: Any = None
        cpu = TorchEagerPlatform()
        self.platform = SimpleNamespace(devices=lambda: [SimpleNamespace(capabilities=["cuda_graph"])],
                                        info=cpu.info, graph=lambda: self.rec)
        model = SimpleNamespace(assembly=SimpleNamespace(states=[], layers=[]), backends={}, stores={},
                                draft_tokens=0, forward=self.rec.forward)
        raw = {"model@1": model, "worker.batch@1": PersistentBatch(cpu, 4, 16, 4),
               "state.weights@1": WeightStore(cpu, "", 17), "kernels.catalog@1": KernelCatalog([])}
        owner = InstanceId(PROC, UnitId("core.plan"), 1)
        self.services = {k: ServiceProxy(Provision(k, owner, obj)) for k, obj in raw.items()}

    def use(self, name: str) -> Any:
        return self.services[name]

    def effect(self, install: Any, **kwargs: Any) -> None:
        self.detach = install()

    def derived(self, *args: Any, **kw: Any) -> None:
        pass

    def provide(self, name: str, value: Any) -> None:
        assert name == "plan@1"
        self.published = value


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("sizes,budget,fail", [
    ([1, 2, 4], 5, 0), ([2, 4], 5, 0), ([1, 4], 4, 0), ([1, 2, 4], 5, 2), ([2, 4], 5, 1),
])
def test_all_or_none_and_close_once(monkeypatch: pytest.MonkeyPatch, sizes: list[int],
                                    budget: int, fail: int, required: bool) -> None:
    ctx = Context(fail)
    memory = iter([20, 25])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: next(memory))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = {"plan.cuda_graph": "required" if required else "auto", "plan.graph_memory_bytes": budget,
              "plan.draft_chain_graph": False, "plan.graph_buckets": sizes, "batch.max_rows": 4, "holder.sleep": False}
    accepted = not fail and budget >= 5
    probe = [] if 1 in sizes else [1]
    capture_order = probe + sizes[::-1]
    if required and not accepted:
        with pytest.raises(MemoryError):
            Unit(ctx, config)
        assert ctx.published is None
    else:
        plans = Unit(ctx, config).plans
        assert ctx.published is plans
        assert plans.buckets("decode") == (sizes if accepted else [])
        summary = plans.resolved["cuda_graph"]
        assert summary["buckets"] == plans.buckets("decode")
        assert bool(summary["reason"]) != accepted
        if accepted:
            assert summary["kept_bytes"] == 5
            assert ctx.rec.closed == probe
            ctx.use("worker.batch@1").prepare(["extra"])
            assert not plans.buckets("decode")
        else:
            assert not plans.graphs and plans.deps is None
    assert ctx.rec.opened == capture_order[:fail or None]
    slots = list(range(1, len(ctx.rec.opened) + 1))
    if not accepted:
        assert sorted(ctx.rec.closed) == slots
    ctx.detach()
    assert sorted(ctx.rec.closed) == slots
    ctx.use("worker.batch@1").free()
