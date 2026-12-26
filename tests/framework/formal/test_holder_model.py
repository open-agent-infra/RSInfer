"""Solve small state budgets by feasible counts rather than the Holder sizing formula."""
from __future__ import annotations

from fractions import Fraction

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, rule
import pytest

from core.contracts.state import StateDecl
from core.state.holder.unit import Holder, item_bytes

KINDS: tuple[str, ...] = ("k", "v", "r", "w")
STATES = (StateDecl("k", 0, {"a": ((2, 1), "f16")}, "request", 2),
          StateDecl("k", 1, {"a": ((3,), "i8")}, "request", 2),
          StateDecl("v", 0, {"b": ((1,), "i64")}, "request", 2),
          StateDecl("r", 2, {"x": ((2,), "f32"), "y": ((1,), "u8")}, "slot"),
          StateDecl("w", 3, {"buf": ((3, 1), "bf16")}, "slot"))
COST = {"k": 7, "v": 8, "r": 9, "w": 6}


def solve(budget: int, cost: dict[str, int], fixed: dict[str, int], ratio: Fraction,
          slots: int, pages: int) -> dict[str, int] | None:
    out = {k: n for k, n in fixed.items() if n > 0 and k in cost}
    room = budget - sum((1 + out.get(k, 0)) * c for k, c in cost.items())
    page = [k for k in KINDS[:2] if k not in out]
    slot = [k for k in KINDS[2:] if k not in out]
    if room < 0:
        return None
    if slot:
        # Choose the greatest whole slot vector not exceeding its permitted share.
        charge = sum(cost[k] for k in slot)
        feasible = [n for n in range(1, room+1) if n * charge <= room and
                    (n == slots if slots else not page or n * charge <= (room - n * charge) * ratio)]
        if not feasible:
            return None
        out.update(dict.fromkeys(slot, max(feasible)))
    if page:
        for n in range(pages or budget, 0, -1):
            trial = {**out, **dict.fromkeys(page, n)}
            if sum((trial[k]+1)*cost[k] for k in KINDS) <= budget:
                return trial
        return None
    return out


class Budget(RuleBasedStateMachine):
    @initialize(cpu=st.booleans(), asleep=st.booleans(), fraction=st.sampled_from([0.5, 0.75, 1.0]),
                ratio=st.sampled_from([0.0, 0.5, 1.0, 2.0, 3.0]),
                slots=st.integers(0, 6), pages=st.integers(0, 6), total=st.integers(1, 240))
    def create(self, cpu: bool, asleep: bool, fraction: float, ratio: float,
               slots: int, pages: int, total: int) -> None:
        self.h = Holder(total, cpu=cpu, mem_fraction=fraction, state_ratio=ratio, max_slots=slots,
                        max_pages=pages, cpu_bytes=total+7, asleep=asleep)
        self.expected: dict[str, int] = {}
        for k in KINDS:
            assert item_bytes([s for s in STATES if s.kind == k]) == COST[k]

    @rule(weights=st.integers(0, 96),
          fixed=st.dictionaries(st.sampled_from((*KINDS, "unused")), st.integers(0, 5)),
          extra=st.dictionaries(st.sampled_from(KINDS), st.integers(0, 4)))
    def resize(self, weights: int, fixed: dict[str, int], extra: dict[str, int]) -> None:
        h = self.h
        budget = h.cpu_bytes if h.cpu else int(h.device_bytes * Fraction(h.mem_fraction)) - weights
        cost = {k: v + extra.get(k, 0) for k, v in COST.items()}
        answer = (dict.fromkeys(KINDS, 1) if h.asleep else
                  solve(budget, cost, fixed, Fraction(h.state_ratio), h.max_slots, h.max_pages))
        if answer is None:
            with pytest.raises(RuntimeError, match="do not fit"):
                h.size(STATES, weights, extra_item_bytes=extra, fixed_items=fixed)
        else:
            assert h.size(STATES, weights, extra_item_bytes=extra, fixed_items=fixed) == answer
            self.expected = answer
        assert h.sizes == self.expected and h.items("unused") == 0


TestBudget = Budget.TestCase
TestBudget.settings = settings(max_examples=85, stateful_step_count=16, deadline=None, derandomize=True)
