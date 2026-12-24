"""Bounded host staging for small stream-ordered copies. A slot is reusable only after its event."""

from __future__ import annotations

from collections.abc import Sequence

import torch


class PinnedRing:
    def __init__(self) -> None:
        self.slots: list[tuple[torch.Tensor, torch.cuda.Event] | None] = [None] * 8
        self.cursor = 0

    def _reserve(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.cuda.Event]:
        index = self.cursor
        self.cursor = (index + 1) % len(self.slots)
        pair = self.slots[index]
        if pair and not pair[1].query():
            pair[1].synchronize()
        size = tensor.numel() * tensor.element_size()
        if not pair or pair[0].numel() < size:
            # The same slot serves inference-mode masks and ordinary prefetch calls.
            with torch.inference_mode(False):
                host = torch.empty(max(512, size), dtype=torch.uint8, pin_memory=True)
            pair = self.slots[index] = (host, torch.cuda.Event())
        return pair[0][:size].view(tensor.dtype).reshape(tensor.shape), pair[1]

    def tensor(self, values: Sequence[float] | Sequence[int] | torch.Tensor, dtype: torch.dtype,
               device: torch.device) -> torch.Tensor:
        if isinstance(values, torch.Tensor):
            return values.to(device=device, dtype=dtype)
        return self.upload(torch.tensor(values, dtype=dtype), device)

    def upload(self, values: torch.Tensor, device: torch.device) -> torch.Tensor:
        if device.type != "cuda":
            return values.to(device)
        staging, event = self._reserve(values)
        staging.copy_(values)
        result = staging.to(device, non_blocking=True)
        event.record(torch.cuda.current_stream(device))
        return result

    def vectors(self, dtype: torch.dtype, chunks: Sequence[Sequence[int]], device: torch.device) -> tuple[torch.Tensor, ...]:
        """Pack independent metadata vectors in a single event-fenced H2D."""
        flat: list[int] = []
        for chunk in chunks:
            flat.extend(chunk)
        return self.tensor(flat, dtype, device).split([len(x) for x in chunks])

    def indices(self, values: Sequence[int], device: torch.device) -> torch.Tensor:
        return self.upload(torch.tensor(values, dtype=torch.int64), device)

    def download(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        if not values.is_cuda:
            return values, None
        staging, event = self._reserve(values)
        staging.copy_(values, non_blocking=True)
        event.record(torch.cuda.current_stream(values.device))
        return staging, event
