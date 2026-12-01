"""Per-request output-token counts for additive OpenAI sampling penalties."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from core.contracts.records import RowDelta
from core.contracts.sampling import SamplingParams


def _upload(values: Sequence[int] | Sequence[float], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    host = torch.tensor(values, dtype=dtype)
    return host.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else host.to(device)


@dataclass
class _History:
    prefix: tuple[int, ...]
    counts: torch.Tensor | None = None
    vocab_size: int | None = None

    def on_device(self, vocab: int, device: torch.device) -> torch.Tensor:
        if self.counts is None:
            counts = torch.zeros(vocab, dtype=torch.int32, device=device)
            if self.prefix:
                ids = _upload(self.prefix, torch.int64, device)
                counts.index_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
            self.counts = counts
            self.prefix = ()
        return self.counts


class OutputPenalties:
    """Follow RowDelta lifetimes and update only chosen tokens on the execution stream."""

    def __init__(self) -> None:
        self._histories: dict[int, _History] = {}

    def apply_delta(self, delta: RowDelta) -> None:
        if delta.full:
            self._histories.clear()
        for row in delta.removed.values():
            self._histories.pop(int(row), None)
        for row in delta.added:
            if row.sampling.has_output_penalties:
                self._histories[row.row] = _History(row.output_prefix)
            else:
                self._histories.pop(row.row, None)

    def sample(self, sampler: Any, logits: torch.Tensor, rows: Sequence[int],
               params: Sequence[SamplingParams], positions: Sequence[int] | torch.Tensor) -> torch.Tensor:
        if not self._histories:
            return sampler.sample(logits, params, positions)
        selected: list[tuple[int, _History]] = []
        for i, row in enumerate(rows):
            if (history := self._histories.get(row)) is not None:
                history.vocab_size = logits.shape[-1]
                if history.prefix or history.counts is not None:
                    selected.append((i, history))
        if not selected:
            return sampler.sample(logits, params, positions)
        indices = [i for i, _ in selected]
        index = _upload(indices, torch.int64, logits.device)
        # Keep zero-penalty rows on their original sampler input and dtype, even in mixed batches.
        adjusted = logits.index_select(0, index).float()
        for j, (i, history) in enumerate(selected):
            counts = history.on_device(logits.shape[-1], logits.device)
            setting = params[i]
            if setting.frequency_penalty:
                adjusted[j].add_(counts, alpha=-setting.frequency_penalty)
            if setting.presence_penalty:
                adjusted[j].add_(counts.ne(0), alpha=-setting.presence_penalty)
        selected_positions = (positions.index_select(0, index) if isinstance(positions, torch.Tensor)
                              else [positions[i] for i in indices])
        original = sampler.sample(logits, params, positions).clone() if len(selected) < len(rows) else None
        penalized = sampler.sample(adjusted, [params[i] for i in indices], selected_positions)
        if original is None:
            return penalized
        return original.index_copy_(0, index, penalized.to(original.dtype))

    def record(self, rows: Sequence[int], tokens: torch.Tensor,
               next_tokens: Sequence[int] = ()) -> None:
        """Record a single chosen token per selected row, skipping known prompt continuations."""
        if not self._histories:
            return
        for i, row in enumerate(rows):
            history = self._histories.get(row)
            if history is not None and (not next_tokens or next_tokens[i] < 0):
                assert history.vocab_size is not None
                counts = history.on_device(history.vocab_size, tokens.device)
                ids = tokens[i:i + 1].to(torch.int64)
                counts.index_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))

    def predict_drafts(
        self, sampler: Any, logits: torch.Tensor, drafts: torch.Tensor, rows: Sequence[int],
        params: Sequence[SamplingParams], starts: torch.Tensor, indices: torch.Tensor,
    ) -> torch.Tensor:
        """Draw the target token at each position assuming the drafts before it were accepted."""
        _, steps, vocab = logits.shape
        n = len(rows)
        device = logits.device
        # Only these rows need FP32 logits. The ordinary sampler must see the original dtype on
        # unpenalized rows, since some backends apply softmax in that dtype.
        adjusted = logits.index_select(0, indices).float()
        draft_ids = drafts.index_select(0, indices).to(torch.int64)
        history = [self._histories[row].on_device(vocab, device) for row in rows]
        counts = history[0].unsqueeze(0) if n == 1 else torch.stack(history)
        frequency = _upload([p.frequency_penalty for p in params], torch.float32, device).view(n, 1, 1)
        presence = _upload([p.presence_penalty for p in params], torch.float32, device).view(n, 1, 1)
        positions = torch.arange(steps, dtype=torch.int64, device=device)
        # Every affected ID now has its exact count at each position. Duplicated IDs give the same
        # correction, including when the same token occurs multiple times in the draft prefix.
        ids = draft_ids[:, None, :].expand(-1, steps, -1)
        same = draft_ids[:, :, None] == draft_ids[:, None, :]
        cumulative = same.cumsum(dim=-1, dtype=torch.int32).transpose(1, 2)
        provisional = torch.cat((cumulative.new_zeros((n, 1, steps - 1)), cumulative), dim=1)
        draft_counts = counts.gather(1, draft_ids)[:, None, :] + provisional
        draft_logits = adjusted.gather(2, ids)
        draft_logits.addcmul_(draft_counts, frequency, value=-1)
        draft_logits.addcmul_(draft_counts.ne(0), presence, value=-1)
        adjusted.addcmul_(counts[:, None, :], frequency, value=-1)
        adjusted.addcmul_(counts.ne(0)[:, None, :], presence, value=-1)
        adjusted.scatter_(2, ids, draft_logits)
        flat_positions = (starts.index_select(0, indices)[:, None] + positions).flatten()
        draws: torch.Tensor = sampler.sample(
            adjusted.view(n * steps, vocab), [p for p in params for _ in range(steps)], flat_positions,
        )
        return draws.reshape(n, steps).to(torch.int64, copy=True)

    def record_verified(self, rows: Sequence[int], tokens: torch.Tensor, lengths: torch.Tensor) -> None:
        """Commit accepted drafts and the target draw without reading lengths back to the host."""
        columns = torch.arange(tokens.shape[1], device=tokens.device)
        committed = columns[None, :] < lengths[:, None]
        # Unused suffixes can contain placeholder values. Mask their IDs before scattering.
        ids = torch.where(committed, tokens, 0).to(torch.int64)
        increments = committed.to(torch.int32)
        for row, token_ids, values in zip(rows, ids.unbind(), increments.unbind(), strict=True):
            counts = self._histories[row].counts
            assert counts is not None
            counts.scatter_add_(0, token_ids, values)
