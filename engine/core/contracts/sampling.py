"""Sampling parameters: the frontend gives them with a request (``core.contracts.requests``),
the scheduler passes them on to the worker's persistent batch (``core.contracts.records``).
"""

from __future__ import annotations

import msgspec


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

    @property
    def has_output_penalties(self) -> bool:
        return self.presence_penalty != 0.0 or self.frequency_penalty != 0.0
