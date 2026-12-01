"""``core.state.events``: scheduler-side persistent KV cache event publisher (``events.kv@1``)."""

from __future__ import annotations

from typing import Any

import msgspec

from .publisher import Config, Publisher


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        event_config = msgspec.convert(config["kv_events_config"], Config)
        publisher = Publisher(event_config, rank=0)
        ctx.effect(lambda: publisher.close, label="KV event publisher")
        ctx.provide("events.kv@1", publisher)
