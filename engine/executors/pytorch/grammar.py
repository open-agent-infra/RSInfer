"""Token masks and matcher state for constrained rows on a PyTorch worker."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from core.contracts.records import RowDelta


@dataclass
class _RowGrammar:
    matcher: Any
    stop_ids: tuple[int, ...]
    error: str | None = None


class GrammarConstraints:
    def __init__(self, tokenizer_path: str) -> None:
        self.tokenizer_path = tokenizer_path
        self._rows: dict[int, _RowGrammar] = {}
        self._compiler: Any = None
        self._xgrammar: Any = None
        self._vocab_size = 0

    def _load(self) -> None:
        if self._compiler is not None:
            return
        if not self.tokenizer_path:
            raise ValueError("grammar decoding requires a local tokenizer directory")
        transformers = importlib.import_module("transformers")
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.tokenizer_path, local_files_only=True, use_fast=True,
        )
        self._xgrammar = importlib.import_module("xgrammar")
        self._vocab_size = len(tokenizer)
        info = self._xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=self._vocab_size)
        self._compiler = self._xgrammar.GrammarCompiler(
            info, max_threads=2, cache_limit_bytes=64 * 1024 * 1024,
        )

    def apply_delta(self, delta: RowDelta) -> None:
        if delta.full:
            self._rows.clear()
        for row in delta.removed.values():
            self._rows.pop(int(row), None)
        for added in delta.added:
            grammar = added.sampling.grammar
            if grammar is None:
                self._rows.pop(added.row, None)
                continue
            stop_ids = added.sampling.grammar_stop_ids
            fallback_stops = stop_ids if stop_ids else (0,)
            try:
                self._load()
                if not stop_ids or any(not 0 <= token < self._vocab_size for token in stop_ids):
                    raise ValueError("grammar decoding requires valid stop token IDs")
                matcher = self._xgrammar.GrammarMatcher(
                    self._compiler.compile_structural_tag(grammar), override_stop_tokens=list(stop_ids),
                )
            except (ModuleNotFoundError, ImportError, ValueError, RuntimeError, OSError) as exc:
                self._rows[added.row] = _RowGrammar(None, fallback_stops, error=str(exc))
                continue
            state = _RowGrammar(matcher, stop_ids)
            for token in added.output_prefix:
                if not matcher.accept_token(token):
                    state.error = "the restored output prefix violates its structural tag"
                    break
            self._rows[added.row] = state

    def indices(self, rows: Sequence[int], wanted: Sequence[bool] | None = None) -> list[int]:
        if not self._rows:
            return []
        return [i for i, row in enumerate(rows) if row in self._rows and (wanted is None or wanted[i])]

    @staticmethod
    def _fallback_stop(state: _RowGrammar, vocab_limit: int) -> int:
        if state.stop_ids and 0 <= state.stop_ids[0] < vocab_limit:
            return state.stop_ids[0]
        return 0

    def mask(self, logits: torch.Tensor, rows: Sequence[int], indices: list[int]) -> None:
        if not indices:
            return
        active = [
            i for i in indices
            if (state := self._rows[rows[i]]).error is None and state.matcher is not None
        ]
        # CUDA graph replay returns inference tensors that sampling masks update in place.
        with torch.inference_mode():
            live: list[int] = []
            mask: Any = None
            tail = 0
            if active:
                if logits.shape[-1] < self._vocab_size:
                    raise ValueError("the model output head is smaller than the grammar vocabulary")
                mask = self._xgrammar.allocate_token_bitmask(len(rows), self._vocab_size)
                tail = (1 << (self._vocab_size % 32 or 32)) - 1
            for i in indices:
                state = self._rows[rows[i]]
                if state.error is None and state.matcher is not None and not state.matcher.is_terminated():
                    if not state.matcher.fill_next_token_bitmask(mask, i):
                        continue
                    if bool(mask[i, :-1].any()) or int(mask[i, -1]) & tail:
                        live.append(i)
                        continue
                    state.error = "the structural tag allows no token at this point in generation"
                # Keep overlapped steps safe while the scheduler retires a failed row or an EOS.
                # For a failed row the scheduler discards this bookkeeping token.
                logits[i].fill_(-torch.inf)
                logits[i, self._fallback_stop(state, logits.shape[-1])] = 0
            if live:
                self._xgrammar.apply_token_bitmask_inplace(
                    logits, mask.to(logits.device), vocab_size=self._vocab_size, indices=live,
                    backend="torch_native",
                )
            # The model's output head can include entries that the tokenizer does not have.
            if active and self._vocab_size > 0 and logits.shape[-1] > self._vocab_size:
                logits[active, self._vocab_size:] = -torch.inf

    def accept(self, rows: Sequence[int], indices: list[int], sampled: torch.Tensor) -> None:
        if not indices:
            return
        # Matchers are CPU state. Wait only when a constrained row actually emitted a token.
        tokens = sampled[indices].tolist()
        for i, token in zip(indices, tokens, strict=True):
            state = self._rows[rows[i]]
            if (
                state.error is None
                and state.matcher is not None
                and not state.matcher.is_terminated()
                and not state.matcher.accept_token(int(token))
            ):
                state.error = "the sampled token violates its structural tag"
            if state.error is not None:
                with torch.inference_mode():
                    sampled[i] = state.stop_ids[0] if state.stop_ids and state.stop_ids[0] >= 0 else 0

    def errors(self, rows: Sequence[int]) -> dict[int, str]:
        if not self._rows:
            return {}
        return {row: error for row in rows if (state := self._rows.get(row)) is not None
                and (error := state.error) is not None}
