from __future__ import annotations

from collections.abc import Sequence

import msgspec
import pytest
import torch

from core.contracts.columns import Column
from core.contracts.records import AddedRow, RowDelta
from core.contracts.sampling import SamplingParams
from executors.pytorch.penalties import OutputPenalties


class Greedy:
    def __init__(self) -> None:
        self.inputs: list[tuple[torch.Tensor, list[int]]] = []

    def sample(self, logits: torch.Tensor, params: Sequence[SamplingParams],
               positions: Sequence[int] | torch.Tensor) -> torch.Tensor:
        self.inputs.append((logits, list(positions.tolist()) if isinstance(positions, torch.Tensor)
                            else list(positions)))
        return logits.argmax(dim=-1).to(torch.int32)


@pytest.mark.parametrize('params, expected', [
    (SamplingParams(frequency_penalty=2), [1.0,1.0,3.0]),
    (SamplingParams(presence_penalty=2), [3.0,1.0,3.0]),
    (SamplingParams(presence_penalty=-2), [7.0,5.0,3.0]),
    (SamplingParams(frequency_penalty=2,presence_penalty=1), [0.0,0.0,3.0]),
])
def test_additive_penalties_use_generated_counts_before_sampling(params: SamplingParams,
                                                                expected: list[float]) -> None:
    controller = OutputPenalties()
    controller.apply_delta(RowDelta([AddedRow(0,5,params,(0,0,1))],full=True))
    sampler = Greedy()
    logits = torch.tensor([[5.0,3.0,3.0]],dtype=torch.bfloat16)
    result = controller.sample(sampler,logits,[0],[params],torch.tensor([17]))
    assert sampler.inputs[0][0].tolist() == [expected]
    assert sampler.inputs[0][0].dtype == torch.float32 and sampler.inputs[0][1] == [17]
    assert logits.tolist() == [[5.0,3.0,3.0]]
    assert result.tolist() == [expected.index(max(expected))]


def test_first_generated_token_keeps_original_sampler_and_dtype() -> None:
    params = SamplingParams(presence_penalty=-2)
    controller = OutputPenalties()
    controller.apply_delta(RowDelta([AddedRow(0, 1, params)], full=True))
    sampler = Greedy()
    logits = torch.tensor([[5.0, 4.0]], dtype=torch.bfloat16)
    first = controller.sample(sampler, logits, [0], [params], [4])
    assert sampler.inputs[0][0] is logits and first.tolist() == [0]
    controller.record([0], first)
    controller.sample(sampler, logits, [0], [params], [5])
    assert sampler.inputs[1][0].tolist() == [[7.0, 4.0]]


def test_mixed_batch_record_resync_and_reuse_preserve_zero_row() -> None:
    active = SamplingParams(frequency_penalty=2)
    zero = SamplingParams()
    controller = OutputPenalties()
    controller.apply_delta(RowDelta([AddedRow(0,4,active,(0,)), AddedRow(1,5,zero)],full=True))
    sampler = Greedy()
    logits = torch.tensor([[5.0,4.0],[5.0,4.0]],dtype=torch.bfloat16)
    tokens = controller.sample(sampler,logits,[0,1],[active,zero],[11,21])
    assert tokens.tolist() == [1,0]
    assert sampler.inputs[0][0] is logits and sampler.inputs[0][1] == [11,21]
    assert sampler.inputs[1][0].tolist() == [[3.0,4.0]]
    controller.record([0,1],tokens,next_tokens=[17,-1])
    assert controller.sample(Greedy(),logits,[0,1],[active,zero],[12,22]).tolist() == [1,0]
    controller.record([0,1],tokens)
    assert controller.sample(Greedy(),logits,[0,1],[active,zero],[12,22]).tolist() == [0,0]
    controller.apply_delta(RowDelta([AddedRow(0,4,active,(0,1)), AddedRow(1,5,zero)],full=True))
    assert controller.sample(Greedy(),logits,[0,1],[active,zero],[12,22]).tolist() == [0,0]
    controller.apply_delta(RowDelta([AddedRow(0,6,zero)],Column.of('i32',[0])))
    sampler = Greedy()
    assert controller.sample(sampler,logits,[0,1],[zero,zero],[7,22]).tolist() == [0,0]
    assert len(sampler.inputs) == 1 and sampler.inputs[0][0] is logits


def test_committed_history_survives_the_row_wire() -> None:
    params = SamplingParams(presence_penalty=-2, frequency_penalty=2)
    delta = RowDelta([AddedRow(3, 19, params, (42, 43, 42))], full=True)
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(delta), type=RowDelta) == delta
    older = msgspec.msgpack.decode(msgspec.msgpack.encode({'temperature': 0.5}), type=SamplingParams)
    assert older.temperature == 0.5 and not older.has_output_penalties


def test_verify_repeated_drafts_and_commit_only_the_accepted_prefix() -> None:
    params = SamplingParams(presence_penalty=-1.25, frequency_penalty=1.5)
    logits = torch.tensor([[[5., 4., 3.], [5., 4., 3.], [5., 4., 3.], [5., 4., 3.]]],
                          dtype=torch.bfloat16)
    drafts = torch.tensor([[0, 0, 2]])
    starts = torch.tensor([11])
    controller = OutputPenalties()
    controller.apply_delta(RowDelta([AddedRow(3, 5, params, (1,))]))
    sampler = Greedy()
    predicted = controller.predict_drafts(sampler, logits, drafts, [3], [params], starts, torch.tensor([0]))
    for i in range(logits.shape[1]):
        reference = OutputPenalties()
        reference.apply_delta(RowDelta([AddedRow(3, 5, params, (1, *drafts[0, :i].tolist()))]))
        scalar = Greedy()
        expected = reference.sample(scalar, logits[:, i], [3], [params], [11 + i])
        assert predicted[0, i].item() == expected.item()
        torch.testing.assert_close(sampler.inputs[0][0][i], scalar.inputs[0][0][0], rtol=0, atol=0)
    assert sampler.inputs[0][1] == [11, 12, 13, 14]
    controller.record_verified([3], torch.tensor([[0, 1, 2, -1]]),
                               torch.tensor([2]))
    actual = Greedy()
    controller.sample(actual, logits[:, 0], [3], [params], [13])
    reference = OutputPenalties()
    reference.apply_delta(RowDelta([AddedRow(3, 5, params, (1, 0, 1))]))
    expected = Greedy()
    reference.sample(expected, logits[:, 0], [3], [params], [13])
    torch.testing.assert_close(actual.inputs[0][0], expected.inputs[0][0], rtol=0, atol=0)
