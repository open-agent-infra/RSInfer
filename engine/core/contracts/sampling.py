"""Sampling parameters: the frontend gives them with a request (``core.contracts.requests``),
the scheduler passes them on to the worker's persistent batch (``core.contracts.records``).
"""

from __future__ import annotations

import math

import msgspec

FP32_TINY = 2.0 ** -126
FP32_MAX = (2.0 - 2.0 ** -23) * 2.0 ** 127


def validate_sampling(temperature: float, top_p: float, top_k: int, presence: float, frequency: float,
                      repetition: float) -> None:
    if not 0 <= temperature <= FP32_MAX or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and nonnegative")
    if not 0 < top_p <= 1 or top_k >= 2**31:
        raise ValueError("top_p or top_k is out of range")
    if not (-2 <= presence <= 2 and -2 <= frequency <= 2):
        raise ValueError("presence_penalty and frequency_penalty must be between -2 and 2")
    if not FP32_TINY <= repetition <= FP32_MAX:
        raise ValueError("repetition_penalty must be a positive finite normal FP32 number")


class SamplingParams(msgspec.Struct, frozen=True):
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    seed: int | None = None
    """Set by the scheduler at admission when the client gave none. The worker draws from
    (seed, position) and keeps no random state: the same tokens however requests are batched,
    and a rebuilt persistent batch samples what the old one would have (§4.3)."""
    grammar: str | None = None
    """An admission-validated XGrammar structural tag, encoded as compact JSON."""
    grammar_stop_ids: tuple[int, ...] = ()
    """The same stop token IDs the scheduler uses for this constrained request."""
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    suppress_stop_ids: tuple[int, ...] = ()
    stop_before_position: int = 0
    """Mask these stops while the position of the last input is below this boundary."""
    mock_generate: bool = False
    """Run real forwards but commit one output token per generation step."""

    def __post_init__(self) -> None:
        validate_sampling(self.temperature, self.top_p, self.top_k, self.presence_penalty, self.frequency_penalty,
                          self.repetition_penalty)
        if self.top_k <= 0 and self.top_k != -1:
            msgspec.structs.force_setattr(self, "top_k", -1)

    @property
    def has_output_penalties(self) -> bool:
        return (
            self.presence_penalty != 0.0
            or self.frequency_penalty != 0.0
            or self.repetition_penalty != 1.0
        )
