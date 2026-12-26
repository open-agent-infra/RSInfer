"""Bind the models to public wire fields, physical capacities and serving entrypoints."""
from __future__ import annotations

import ast
from collections import deque
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch

from core.common.ids import HostId
from core.contracts.columns import Column
from core.contracts.records import AddedRow, StateAssign, StateCopy, StateTrack
from core.contracts.requests import REQUESTS, AbortRequest, NewRequest, Requests, TokenEvents
from core.contracts.serving import ReturnRoute
from core.ipc import records, stream
from core.worker.unit import DEPTH
from executors.pytorch.spec import Accepted, SpecWorkspace
from frontend.transport import SchedulerGeneration, StepChannel, _Send
from worker.batch.unit import _BatchUploadRing


def test_transport_and_ownership_contracts() -> None:
    for model, names in [
        (NewRequest, "request prompt sampling max_tokens stop_token_ids"),
        (AbortRequest, "request reason"), (Requests, "new abort"),
        (TokenEvents, "identity requests offsets tokens finished errors"),
        (ReturnRoute, "tokens"), (AddedRow, "row request sampling"),
        (StateAssign, "kind rows offsets ids"), (StateCopy, "kind when src dst"),
        (StateTrack, "kind rows dst upto"),
    ]:
        assert model.__struct_fields__ == tuple(names.split())
    assert ReturnRoute.SECTION == "frontend.return_route@1" and TokenEvents in records._decoders
    for cls, names in [
        (SchedulerGeneration, "target incarnation"),
        (_Send, "requests deadline done data sent_to cancelled lock"),
        (Accepted, "rows starts lengths event from_prev superseded"),
    ]:
        assert [f.name for f in fields(cls)] == names.split()
    assert DEPTH == 2 and SpecWorkspace.SLOTS == 8 and _BatchUploadRing.SLOTS == 16
    ws = SpecWorkspace(None, 3, device=torch.device("cpu"))
    assert ws.host.shape == ws.device.shape == (8, 6) and len(ws.copied) == 8
    assert ws.accept_out.shape == (4, 9)


def test_step_channel_reuses_encoding_and_observes_generation_only_after_success() -> None:
    local, first, second = (stream.StreamAddress(HostId("host"), f"ring-{i}") for i in range(3))
    generation = SchedulerGeneration(first, 7)
    channel = StepChannel(local.host, cast(Any, SimpleNamespace(address=local)), cast(Any, None),
                          generation=generation)
    sent: list[bytes] = []
    outcomes = iter(["unavailable", "timeout", "accepted"])

    def write(raw: bytes, **kwargs: Any) -> bool:
        sent.append(raw)
        action = next(outcomes)
        if action == "timeout":
            raise TimeoutError
        return action == "accepted"

    channel.writer = cast(Any, SimpleNamespace(address=second, write=write))
    ack: list[Any] = []
    packet = Requests(new=[NewRequest(1, Column.of("i64", [1]))])
    entry = _Send(packet, float("inf"), ack.append)
    queue = deque([entry])
    for _ in range(2):
        channel._flush(queue)
        assert channel.sequence == 0 and not ack and queue[0] is entry
        assert generation.target == first and entry.sent_to is None
    channel._flush(queue)
    assert channel.sequence == 1 and not queue and ack == [8] and entry.sent_to == 8
    assert generation.target == second and sent[0] is sent[1] is sent[2]
    record = records.decode_record(sent[0])
    assert record.schema == REQUESTS and record.epoch == 0
    parts = records.read_sections(record, {Requests.SECTION: Requests, ReturnRoute.SECTION: ReturnRoute}).unwrap()
    assert parts == {Requests.SECTION: packet, ReturnRoute.SECTION: ReturnRoute(local)}
    channel._moved_to(None)
    channel._moved_to(second)
    assert channel.incarnation == 8
    expired = _Send(packet, 0, ack.append)
    channel._flush(deque([expired]))
    assert ack == [8, None] and channel.sequence == 1 and expired.data is None


def test_hot_entrypoints_keep_synchronization_out_of_the_replay_path() -> None:
    root = Path(__file__).resolve().parents[3] / "engine"
    targets = {
        "core/plan/graph.py": "run run_dev run_fast run_padding",
        "core/plan/unit.py": "get verify verify_dev prefill_hidden draft draft_extend_fast draft_chain_dev draft_decode_dev",
        "worker/batch/unit.py": "check apply _assign_batch record_dev can_advance_spec _submit_copy",
        "executors/pytorch/spec.py": "prefill decode supersede can_async_decode settle_ready _settle_one upload upload_1d",
        "frontend/http/api.py": "submit _submit open_requests deliver _ack wait_for_ack stream_completions completion",
        "core/sched/loop.py": "step _collect _take_result _retire_ready _retire _kept _plan _decide _plan_step _carry_out",
        "core/state/alloc/pool.py": "admit take snapshot cancel release _free_ready retire",
        "core/state/alloc/radix.py": "match insert admit _resolve_match reserve cancel commit retire release _finish_ready",
    }
    forbidden = {"torch.cuda.synchronize", "copy.deepcopy", "threading.Lock", "asyncio.Lock", "RLock", "Lock"}
    for file, methods in targets.items():
        tree = ast.parse((root / file).read_text())
        names = set(methods.split())
        found: set[str] = set()
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.name not in names:
                continue
            found.add(fn.name)
            for call in (node for node in ast.walk(fn) if isinstance(node, ast.Call)):
                target = ast.unparse(call.func)
                assert target not in forbidden and not target.endswith(".RLock"), (file, fn.name, call.lineno, target)
        assert found == names, (file, names - found)
