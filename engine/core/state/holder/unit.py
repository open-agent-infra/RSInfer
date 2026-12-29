"""``core.state.holder``: the device memory budget of the state kinds (``state.holder@1``).

- The weights and the state pools together take ``holder.mem_fraction`` of the device; the rest is
  left for activations and the runtime. So the states get ``total * mem_fraction - weights``.
- The slot kinds get ``r / (1 + r)`` of that, ``r = holder.state_ratio``, or exactly
  ``holder.max_slots`` slots when set; the paged kinds (KV) get what is left.
- Fixed counts are charged independently. Automatic pools of the same lifetime share a
  request count. Every kind pays for one padding item as well.
- On a CPU device the states get ``holder.cpu_bytes``: the machine's memory is not the budget.
- Asleep (``holder.sleep``), every kind gets one item, whatever the budget or the stores' own
  counts say: the engine gives its device memory back
  and serves nothing (the scheduler refuses requests), so one item only keeps the shapes valid.

The weights' size is what the model allocated, not a measurement: memory the runtime or another
library takes is what the remaining ``1 - mem_fraction`` is for.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from core.contracts.state import StateDecl

DTYPE_BYTES = MappingProxyType({"u8": 1, "i8": 1, "fp8": 1, "fp8_e4m3": 1, "bf16": 2, "f16": 2, "f32": 4, "i32": 4, "i64": 8, "f64": 8})


def item_bytes(decls: Sequence[StateDecl]) -> int:
    """Bytes of one item of a kind: every layer's tensors of it."""
    return sum(math.prod(shape) * DTYPE_BYTES[dtype] for d in decls for shape, dtype in d.tensors.values())


def max_i64_items(decls: Sequence[StateDecl]) -> int:
    """Maximum usable item count whose 1-based physical slot indices fit in signed ``int64``."""
    first = decls[0]
    if any((d.kind, d.lifetime, d.tokens_per_item) != (first.kind, first.lifetime, first.tokens_per_item)
           for d in decls):
        raise ValueError(f"layers sharing state kind {first.kind!r} must use the same item geometry")
    width = 1 if first.lifetime == "slot" else first.tokens_per_item
    if width <= 0:
        raise ValueError(f"state kind {first.kind!r} needs a positive item width")
    limit = (1 << 63) // width - 1
    if limit < 1:
        raise ValueError(f"state kind {first.kind!r} item width {width} exceeds the int64 slot limit")
    return limit


class Holder:
    """``state.holder@1``."""

    def __init__(self, device_bytes: int, *, cpu: bool, mem_fraction: float, state_ratio: float,
                 max_slots: int, cpu_bytes: int, asleep: bool = False, max_pages: int = 0) -> None:
        if not 0 < mem_fraction <= 1 or state_ratio < 0 or max_slots < 0 or max_pages < 0:
            raise ValueError("holder.mem_fraction must be in (0, 1], state_ratio, max_slots, and max_pages >= 0")
        self.device_bytes, self.cpu = device_bytes, cpu
        self.mem_fraction, self.state_ratio, self.max_slots, self.cpu_bytes = mem_fraction, state_ratio, max_slots, cpu_bytes
        self.max_pages = max_pages
        self.asleep = asleep
        self.sizes: dict[str, int] = {}

    def size(self, states: Sequence[StateDecl], weights_bytes: int,
             *, extra_item_bytes: Mapping[str, int] | None = None,
             fixed_items: Mapping[str, int] | None = None) -> Mapping[str, int]:
        kinds: dict[str, list[StateDecl]] = {}
        for d in states:
            kinds.setdefault(d.kind, []).append(d)
        limits = {kind: max_i64_items(decls) for kind, decls in kinds.items()}
        per_item = {
            kind: item_bytes(decls) + (extra_item_bytes.get(kind, 0) if extra_item_bytes else 0)
            for kind, decls in kinds.items()
        }
        if any(cost <= 0 for cost in per_item.values()):
            raise ValueError("each state kind needs a positive item cost")
        for k, n in (fixed_items or {}).items():
            if k in kinds and n < 0:
                raise ValueError(f"{k} fixed capacity {n} must be >= 0")
        fixed = {k: n for k, n in (fixed_items or {}).items() if k in kinds and n > 0}
        for k, n in fixed.items():
            if n > limits[k]:
                raise ValueError(f"{k} fixed capacity {n} exceeds the int64 slot limit {limits[k]}")
        slots = [k for k, ds in kinds.items() if k not in fixed and ds[0].lifetime == "slot"]
        pages = [k for k in kinds if k not in fixed and k not in slots]
        if slots:
            slot_limit = min(limits[k] for k in slots)
            if self.max_slots > slot_limit:
                raise ValueError(f"holder.max_slots={self.max_slots} exceeds the int64 slot limit {slot_limit}")
        if pages:
            page_limit = min(limits[k] for k in pages)
            if self.max_pages > page_limit:
                raise ValueError(f"holder.max_pages={self.max_pages} exceeds the int64 slot limit {page_limit}")
        if self.asleep:
            self.sizes = dict.fromkeys(kinds, 1)
            print(f"core.state.holder: asleep (holder.sleep): one item of each of {sorted(kinds)}", file=sys.stderr,
                  flush=True)
            return dict(self.sizes)
        budget = self.cpu_bytes if self.cpu else int(self.device_bytes * self.mem_fraction) - weights_bytes
        available = budget - sum(per_item.values()) - sum(per_item[k] * n for k, n in fixed.items())
        slot_bytes = sum(per_item[k] for k in slots)
        page_bytes = sum(per_item[k] for k in pages)
        sizes = dict(fixed)
        cap_notes: list[str] = []
        if slots:
            slot_limit = min(limits[k] for k in slots)
            share = int(available * self.state_ratio / (1 + self.state_ratio)) if pages else available
            uncapped_slots = self.max_slots or share // slot_bytes
            count = min(uncapped_slots, slot_limit)
            if not self.max_slots and uncapped_slots > slot_limit:
                cap_notes.append(f"slots capped at int64 limit {slot_limit}")
            sizes.update(dict.fromkeys(slots, count))
            available -= count * slot_bytes
        if pages:
            page_limit = min(limits[k] for k in pages)
            uncapped = available // page_bytes
            page_cap = min(self.max_pages, page_limit) if self.max_pages else page_limit
            page_count = min(uncapped, page_cap)
            if self.max_pages and uncapped > self.max_pages:
                cap_notes.append(f"capped by holder.max_pages={self.max_pages}")
            elif uncapped > page_limit:
                cap_notes.append(f"pages capped at int64 limit {page_limit}")
            sizes.update(dict.fromkeys(pages, page_count))
        if available < 0 or any(n < 1 for n in sizes.values()):
            source = "holder.cpu_bytes" if self.cpu else (
                f"{self.mem_fraction} of {self.device_bytes / 2**30:.1f} GiB less {weights_bytes / 2**30:.2f} GiB of weights")
            raise RuntimeError(f"the states do not fit: {budget / 2**30:.2f} GiB for them ({source}); a slot takes "
                               f"{slot_bytes / 2**20:.1f} MiB, a page {page_bytes / 2**10:.1f} KiB")
        self.sizes = sizes
        cap_note = f" ({'; '.join(cap_notes)})" if cap_notes else ""
        print(f"core.state.holder: {budget / 2**30:.2f} GiB for states{cap_note}: "
              + ", ".join(f"{k} {n} ({n * per_item[k] / 2**30:.2f} GiB)" for k, n in self.sizes.items()),
              file=sys.stderr, flush=True)
        return dict(self.sizes)

    def items(self, kind: str) -> int:
        return self.sizes.get(kind, 0)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        device = ctx.platform.devices()[0]
        ctx.provide("state.holder@1", Holder(device.total_bytes, cpu="cpu" in device.capabilities,
                                             mem_fraction=config["holder.mem_fraction"],
                                             state_ratio=config["holder.state_ratio"],
                                             max_slots=config["holder.max_slots"], cpu_bytes=config["holder.cpu_bytes"],
                                             asleep=config["holder.sleep"], max_pages=config["holder.max_pages"]))
