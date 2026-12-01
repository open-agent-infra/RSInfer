from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast

import torch

from core.contracts.columns import Column
from core.contracts.records import AddedRow, BatchPlan, RowDelta, StateOps
from core.contracts.sampling import SamplingParams
from core.plan.graph import DraftChainGraphPlan
from core.plan.unit import Plans
from executors.pytorch.spec import Speculative
from platforms.torch_eager import TorchEagerPlatform
from worker.batch.unit import PersistentBatch


def test_draft_chain_graph_plan_fuses_multistep_draft_chain_exact_with_padding() -> None:
    """DraftChainGraphPlan fuses all D-2 draft decode forwards, req_to_token lookups, and argmax
    into a single graph replay matching step-by-step eager draft outputs bit-for-bit across
    shrinking and growing batch sizes (e.g. EAGLE 5/1/6 -> 4 fused steps)."""

    class FakeBackend:
        def __init__(self) -> None:
            self.layouts: dict[int, Any] = {}
            self.dirty_from: dict[int, int] = {}

        def supports_draft_chain_dev(self, device: torch.device) -> bool:
            del device
            return True

        def draft_graph_layout(self, size: int) -> Any:
            return self.layouts.get(size)

        def prepare(self, batch: Any, plan: Any, key: Any) -> None:
            del batch, plan
            size = key.bucket
            if size not in self.layouts:
                self.layouts[size] = SimpleNamespace(
                    row_indices=torch.zeros(size, dtype=torch.int64),
                    out_loc=torch.zeros(size, dtype=torch.int64),
                    token_seq_lens=torch.ones(size, dtype=torch.int32),
                )
                self.dirty_from[size] = size
            m = self.layouts[size]
            m.row_indices.zero_()
            m.out_loc.zero_()
            m.token_seq_lens.fill_(1)

        def prepare_draft_chain_dev(self, batch: Any, size: int, idx_dev: torch.Tensor) -> bool:
            del batch
            m = self.layouts.get(size)
            if m is None:
                return False
            n = int(idx_dev.shape[0])
            dirty = self.dirty_from.get(size, size)
            if n < dirty:
                m.row_indices[n:dirty].zero_()
            self.dirty_from[size] = n
            if n:
                m.row_indices[:n].copy_(idx_dev)
            return True

    class ToyDraftModel:
        def __init__(self, backend: FakeBackend, vocab: int = 32) -> None:
            self.backend = backend
            self.vocab = vocab
            self.recorded_steps: list[tuple[list[int], list[int], list[int]]] = []

        def draft_forward(self, input_ids: torch.Tensor, positions: torch.Tensor, hidden: torch.Tensor,
                          last_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            del last_index
            size = int(input_ids.shape[0])
            m = self.backend.layouts[size]
            self.recorded_steps.append((positions.tolist(), m.out_loc.tolist(), m.token_seq_lens.tolist()))
            h0 = hidden[:, 0].to(torch.int64)
            target = (input_ids * 3 + positions * 5 + m.out_loc * 7 + m.token_seq_lens.to(torch.int64) + h0) % self.vocab
            logits = torch.full((size, self.vocab), -10.0, dtype=torch.float32)
            logits[torch.arange(size), target] = 10.0
            return logits, hidden + 1.0

    class FakeRecorder:
        def __init__(self) -> None:
            self.replays = 0
            self._last_holder: dict[str, Any] = {}

        @contextmanager
        def warmup(self) -> Generator[None, None, None]:
            yield

        @contextmanager
        def capture(self) -> Generator[Any, None, None]:
            holder: dict[str, Any] = {}

            class Graph:
                def replay(_self) -> None:
                    self.replays += 1
                    plan_ref = holder["plan"]
                    plan_ref._step0_logits = plan_ref._forward_chain(holder["batch"], holder["model"])

                def close(_self) -> None:
                    pass

            holder["graph"] = Graph()
            self._last_holder = holder
            yield holder["graph"]

    plat = TorchEagerPlatform()
    batch = PersistentBatch(plat, max_rows=8, max_context_len=32, page_size=4)
    try:
        steps = 6  # EAGLE 5/1/6 => D - 2 = 4 fused draft steps
        batch.prepare_spec(steps, hidden_size=4, dtype="bf16")
        bufs = batch.binding.buffers()
        for r in range(1, 5):
            for p in range(32):
                bufs["req_to_token"][r, p] = r * 100 + p
            bufs["spec.drafts"][r, 0] = r + 2
            bufs["spec.hidden"][r] = float(r)

        backend = FakeBackend()
        model = ToyDraftModel(backend)
        recorder = FakeRecorder()

        chain1 = DraftChainGraphPlan(1, steps, torch.device("cpu"), [cast(Any, backend)])
        chain4 = DraftChainGraphPlan(4, steps, torch.device("cpu"), [cast(Any, backend)])
        for plan in (chain1, chain4):
            orig_capture = recorder.capture

            @contextmanager
            def bind_capture(p: Any = plan) -> Generator[Any, None, None]:
                with orig_capture() as g:
                    recorder._last_holder["plan"] = p
                    recorder._last_holder["batch"] = batch
                    recorder._last_holder["model"] = model
                    yield g

            recorder.capture = bind_capture  # type: ignore[method-assign]
            plan.capture(batch, model, [], recorder)
            recorder.capture = orig_capture  # type: ignore[method-assign]

        def reference_chain(idx_list: list[int], start_list: list[int]) -> list[list[int]]:
            out: list[list[int]] = []
            for r, s in zip(idx_list, start_list, strict=True):
                tok = int(bufs["spec.drafts"][r, 0].item())
                h0 = float(bufs["spec.hidden"][r, 0].item())
                seq = [tok]
                for i in range(steps - 2):
                    pos = s + i
                    ol = int(bufs["req_to_token"][r, pos].item())
                    sl = pos + 1
                    tok = (tok * 3 + pos * 5 + ol * 7 + sl + int(h0)) % model.vocab
                    h0 += 1.0
                    seq.append(tok)
                out.append(seq)
            return out

        for idx_list, start_list in (
            ([1, 2, 3, 4], [2, 5, 10, 15]),
            ([3, 1], [12, 4]),
            ([4], [20]),
            ([2, 4, 1], [7, 18, 9]),
        ):
            model.recorded_steps.clear()
            got = chain4.run_dev(batch, len(idx_list), torch.tensor(idx_list, dtype=torch.int64),
                                 torch.tensor(start_list, dtype=torch.int64))
            assert got is not None
            assert got.tolist() == reference_chain(idx_list, start_list)
            assert len(model.recorded_steps) == steps - 2
            for step_pos, step_ol, step_sl in model.recorded_steps:
                for pad_lane in range(len(idx_list), 4):
                    assert step_pos[pad_lane] == 0
                    assert step_ol[pad_lane] == 0
                    assert step_sl[pad_lane] == 1

        plans: Any = Plans(model, [cast(Any, backend)], attention=[cast(Any, backend)])
        plans.deps = SimpleNamespace(valid=lambda: True)
        plans.verify_graphs = {4: SimpleNamespace(extend=object())}
        plans.draft_chain_graphs = {1: chain1, 4: chain4}

        chain_calls = 0
        draft_fallback_calls = 0
        verify_seen_inputs: list[list[int]] = []

        orig_chain_dev = plans.draft_chain_dev

        def spy_chain_dev(b: Any, n: int, idx_d: torch.Tensor, st_d: torch.Tensor,
                          *, sync_bucket: int = 0) -> torch.Tensor | None:
            nonlocal chain_calls
            chain_calls += 1
            return orig_chain_dev(b, n, idx_d, st_d, sync_bucket=sync_bucket)

        def spy_verify(b: Any, v: BatchPlan, inp: torch.Tensor, pos: Any,
                       *, sync_bucket: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
            del b, pos, sync_bucket
            verify_seen_inputs.append(inp.tolist())
            return torch.zeros((len(v.rows) * steps, 8)), torch.zeros((len(v.rows) * steps, 4))

        def spy_draft(b: Any, v: BatchPlan, inp: Any, pos: Any, hid: Any, last_idx: Any,
                      *, sync_bucket: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal draft_fallback_calls
            del b, inp, pos, hid, last_idx, sync_bucket
            if not v.draft_tokens:
                draft_fallback_calls += 1
                raise AssertionError("plans.draft decode fallback must not run when draft_chain_dev succeeds")
            return torch.zeros((len(v.rows), 8)), torch.zeros((len(v.rows), 4))

        plans.draft_chain_dev = spy_chain_dev
        plans.verify = spy_verify
        plans.draft = spy_draft
        plans.commit = lambda *_a, **_kw: None

        class StubSampler:
            def argmax(self, logits: torch.Tensor, *, dtype: torch.dtype = torch.int64) -> torch.Tensor:
                return torch.zeros((logits.shape[0],), dtype=dtype)

            def sample(self, logits: torch.Tensor, params: Any, pos: Any) -> torch.Tensor:
                del params, pos
                return torch.zeros((logits.shape[0],), dtype=torch.int64)

            def accept(self, logits: torch.Tensor, drafts: torch.Tensor, params: Any, starts: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
                del logits, params, starts
                bs = drafts.shape[0]
                return torch.zeros((bs, steps), dtype=torch.int64), torch.ones((bs,), dtype=torch.int64)

        sp = SamplingParams(temperature=0.0)
        batch.apply(RowDelta([AddedRow(0, 1, sp), AddedRow(2, 2, sp)], Column.of("i32", []), True), StateOps())
        batch.speculated([0, 2], [6, 11])
        spec = Speculative(plans, batch, StubSampler(), draft_tokens=steps, hidden_size=4, dtype="bf16")
        dec_plan = BatchPlan(
            Column.of("i32", [0, 2]), Column.of("i32", [1, 1]), Column.of("i32", [6, 11]),
            Column.of("i64", []), Column.of("u8", [1, 1]), "decode", 0, steps)
        expected_drafts = reference_chain([1, 3], [6, 11])
        bonus = torch.tensor([99, 88], dtype=torch.int64)
        spec.decode(dec_plan, [0, 2], [6, 11], bonus, ([], [], []))
        assert chain_calls == 1
        assert draft_fallback_calls == 0
        assert verify_seen_inputs == [[99, *expected_drafts[0], 88, *expected_drafts[1]]]
    finally:
        batch.free()
