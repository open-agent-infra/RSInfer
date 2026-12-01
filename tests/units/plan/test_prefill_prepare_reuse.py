"""Unit tests for Plans.prefill_hidden -> Plans.draft prepare-reuse safety."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from core.contracts.plan import PlanKey
from core.contracts.records import BatchPlan
from core.plan.unit import Plans


class _FakeBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any, PlanKey]] = []

    def prepare(self, batch: Any, plan: Any, key: PlanKey) -> None:
        self.calls.append((batch, plan, key))


class _FakeModel:
    def __init__(self, *, fail_forward: bool = False) -> None:
        self.fail_forward = fail_forward

    def forward_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor):
        if self.fail_forward:
            raise RuntimeError("boom")
        return torch.zeros((1, 4)), torch.zeros((input_ids.shape[0], 4))

    def draft_forward(self, input_ids: torch.Tensor, positions: torch.Tensor, hidden: torch.Tensor, last_index: torch.Tensor):
        return torch.zeros((1, 4)), torch.zeros((1, 4))


class _FakeRows(list[int]):
    def values(self) -> list[int]:
        return list(self)


def _plan(phase: str = "prefill", draft_tokens: int = 0) -> BatchPlan:
    return SimpleNamespace(phase=phase, draft_tokens=draft_tokens, rows=_FakeRows([0]))  # type: ignore[return-value]


def test_draft_reuses_immediately_preceding_prefill_prepare() -> None:
    be = _FakeBackend()
    plans = Plans(_FakeModel(), [be], attention=[be])  # type: ignore[arg-type]
    batch = object()
    p = _plan("prefill")
    x = torch.zeros(4, dtype=torch.int64)
    pos = torch.arange(4, dtype=torch.int64)
    li = torch.tensor([3], dtype=torch.int64)

    _, h = plans.prefill_hidden(batch, p, x, pos, li)  # type: ignore[arg-type]
    assert len(be.calls) == 1
    plans.draft(batch, p, x, pos, h, li)  # type: ignore[arg-type]
    assert len(be.calls) == 1, "draft immediately following prefill_hidden on identical (batch, plan) must reuse prepare"

    # Calling draft a second time must NOT reuse (self-expiring).
    plans.draft(batch, p, x, pos, h, li)  # type: ignore[arg-type]
    assert len(be.calls) == 2


def test_draft_does_not_reuse_on_different_plan_or_after_verify_or_exception() -> None:
    be = _FakeBackend()
    plans = Plans(_FakeModel(), [be], attention=[be])  # type: ignore[arg-type]
    batch = object()
    p1, p2 = _plan("prefill"), _plan("prefill")
    x = torch.zeros(4, dtype=torch.int64)
    pos = torch.arange(4, dtype=torch.int64)
    li = torch.tensor([3], dtype=torch.int64)

    _, h = plans.prefill_hidden(batch, p1, x, pos, li)  # type: ignore[arg-type]
    plans.draft(batch, p2, x, pos, h, li)  # type: ignore[arg-type]
    assert len(be.calls) == 2

    # Intervening verify clears reuse.
    _, h = plans.prefill_hidden(batch, p1, x, pos, li)  # type: ignore[arg-type]
    plans.verify(batch, _plan("decode"), x, pos)  # type: ignore[arg-type]
    plans.draft(batch, p1, x, pos, h, li)  # type: ignore[arg-type]
    assert len(be.calls) == 5

    # Exception during forward_hidden does not arm reuse.
    be2 = _FakeBackend()
    failing = Plans(_FakeModel(fail_forward=True), [be2], attention=[be2])  # type: ignore[arg-type]
    try:
        failing.prefill_hidden(batch, p1, x, pos, li)  # type: ignore[arg-type]
    except RuntimeError:
        pass
    failing.draft(batch, p1, x, pos, h, li)  # type: ignore[arg-type]
    assert len(be2.calls) == 2


