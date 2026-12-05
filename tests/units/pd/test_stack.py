"""Prefill/decode disaggregation through two real engines (doc/specs/2026-11-27-pd-disaggregation.md):
each request goes to a prefill engine, asked for one token, and to a decode engine with the same
bootstrap room, as the router sends them. The decode engine starts from the checkpoint the prefill
engine's worker wrote into its items, computes the rest of the prompt and generates what HF generates
for the whole prompt (fp32: token for token); without a prefill engine it computes the prompt itself
after ``pd.timeout_s``, and generates the same."""

from __future__ import annotations

import socket
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from core.contracts.columns import Column
from core.contracts.requests import Disagg, NewRequest
from core.contracts.sampling import SamplingParams
from core.state.alloc.disagg import DisaggLedger
from core.state.alloc.hierarchy import HierarchicalLedger
from tests.units.pd import fake_transfer_engine
from tests.units.scheduler.support import Bed
from tests.units.support.worker import hf_greedy, hf_model, save_checkpoint, tiny_config
from tests.units.worker.support import RealWorker, stack
from unit.runtime.proxy import provision_of

PREFIX = [(5 * i + 1) % 97 for i in range(90)]
PROMPTS = {1: [*PREFIX, 3, 4, 5], 2: [*PREFIX[:70], 9, 8, 7], 3: PREFIX[:40]}
"""Handoffs at 64, 64 (the prefix of request 1: the prefill engine may have it cached) and 0 (too short:
both engines compute it)."""
STEPS = 6
CONFIG: dict[str, Any] = {"batch.max_context_len": 128}
WORKER: dict[str, Any] = {**CONFIG, "state.kv.pages": 160, "state.gdn.slots": 20}


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path, Any]:
    cfg = tiny_config()
    model = hf_model(cfg)
    return cfg.to_dict(), save_checkpoint(model, tmp_path_factory.mktemp("ckpt")), model


def configs(mode: str, backend: str, timeout_s: float = 30.0, tiers: bool = False
            ) -> tuple[dict[str, Any], dict[str, Any], str]:
    """The scheduler host's and the workers' config of one engine of a pair; its bootstrap address.
    ``tiers``: with the hierarchical cache under the GPU cache (it shares the workers' streams)."""
    port = _port()
    hicache: dict[str, Any] = {"hicache.capacity_bytes": 8 << 20} if tiers else {}
    sched = {"alloc.radix_cache": True, **CONFIG, **hicache, "pd.mode": mode, "pd.bootstrap_port": port,
             "pd.bootstrap_bind": "127.0.0.1", "pd.bootstrap_host": "127.0.0.1", "pd.timeout_s": timeout_s}
    worker = {**WORKER, **hicache, "pd.mode": mode, "pd.transfer_backend": backend, "pd.transfer_port": _port(),
              "pd.transfer_bind": "127.0.0.1", "pd.transfer_host": "127.0.0.1"}
    return sched, worker, f"127.0.0.1:{port}"


def requests(prompts: dict[int, list[int]], bootstrap: str, max_tokens: int) -> Sequence[NewRequest]:
    return [NewRequest(rid, Column.of("i64", p), SamplingParams(temperature=0.0, seed=rid), max_tokens,
                       disagg=Disagg(1000 + rid, bootstrap)) for rid, p in prompts.items()]


def ledger(b: Bed) -> DisaggLedger:
    found = provision_of(cast(Any, b.engine.ledger)).target()
    assert isinstance(found, DisaggLedger)
    return found


def run(beds: Sequence[Bed], done: Callable[[], bool], timeout: float = 60.0, what: str = "") -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, f"timed out: {what} {[b.engine.loop.report() for b in beds]}"
        for b in beds:
            b.turn()


def healthy(b: Bed, workers: Sequence[RealWorker]) -> bool:
    return all(w.loop.failures == 0 for w in workers) and b.engine.loop.report().fault is None


@pytest.mark.parametrize(("backend", "overlap", "tiers"),
                         [("stream", False, False), ("stream", True, False), ("mooncake", False, False),
                          ("stream", False, True)])
def test_the_decode_engine_starts_from_the_prefill_engines_checkpoint_and_follows_hf(
        checkpoint: tuple[dict[str, Any], Path, Any], monkeypatch: pytest.MonkeyPatch, backend: str, overlap: bool,
        tiers: bool) -> None:
    fake_transfer_engine.install(monkeypatch)
    monkeypatch.setenv("MC_FORCE_TCP", "1")
    want = {rid: hf_greedy(checkpoint[2], p, STEPS)[0] for rid, p in PROMPTS.items()}
    p_sched, p_worker, bootstrap = configs("prefill", backend, tiers=tiers)
    d_sched, d_worker, _ = configs("decode", backend, tiers=tiers)
    with stack(checkpoint[0], checkpoint[1], overlap=overlap, token_budget=128, sched=p_sched, **p_worker) as (pb, pw), \
            stack(checkpoint[0], checkpoint[1], overlap=overlap, token_budget=128, sched=d_sched, **d_worker) as (db, dw):
        if tiers:  # backups start once every rank told what its host cache holds
            run([pb, db], lambda: ledger(pb).client.synced and ledger(db).client.synced, what="views")
        pb.client.send(requests(PROMPTS, bootstrap, 1))
        db.client.send(requests(PROMPTS, bootstrap, STEPS))
        run([pb, db], lambda: pb.finished(*PROMPTS)() and db.finished(*PROMPTS)(), what="both engines")
        assert {rid: db.client.outputs[rid].tokens for rid in PROMPTS} == want
        assert {rid: pb.client.outputs[rid].tokens for rid in PROMPTS} == {rid: t[:1] for rid, t in want.items()}
        prefill, decode = ledger(pb), ledger(db)
        run([pb, db], lambda: not prefill.pairs and not decode.pairs and pb.idle() and db.idle(), what="pairs settled")
        assert decode.stats["received"] >= 1 and prefill.stats["sent"] == decode.stats["received"]
        assert decode.stats["failed"] == prefill.stats["failed"] == 0 and decode.stats["gave_up"] == 0
        assert healthy(pb, pw) and healthy(db, dw)
        if tiers:  # the host tier went on beside: the prefill engine backed its checkpoints up
            hierarchy = prefill.inner
            assert isinstance(hierarchy, HierarchicalLedger)
            run([pb, db], lambda: not hierarchy.pending, what="backups")
            assert hierarchy.stats["backups"] >= 1
        assert prefill.check() == [] and decode.check() == [] and not prefill.radix.leases and not decode.radix.leases


def test_without_a_prefill_engine_the_decode_engine_computes_the_prompt_after_the_timeout(
        checkpoint: tuple[dict[str, Any], Path, Any]) -> None:
    want = {rid: hf_greedy(checkpoint[2], p, STEPS)[0] for rid, p in PROMPTS.items()}
    d_sched, d_worker, _ = configs("decode", "stream", timeout_s=1.0)
    nobody = f"127.0.0.1:{_port()}"
    with stack(checkpoint[0], checkpoint[1], token_budget=128, sched=d_sched, **d_worker) as (db, dw):
        db.client.send(requests(PROMPTS, nobody, STEPS))
        run([db], db.finished(*PROMPTS), what="decode alone")
        assert {rid: db.client.outputs[rid].tokens for rid in PROMPTS} == want
        decode = ledger(db)
        run([db], lambda: not decode.pairs and db.idle(), what="pairs settled")
        assert decode.stats["gave_up"] >= 1 and decode.stats["received"] == 0 and healthy(db, dw)
        assert decode.check() == [] and not decode.radix.leases


def test_a_prefill_engine_whose_decode_engine_never_asks_lets_the_checkpoint_go(
        checkpoint: tuple[dict[str, Any], Path, Any]) -> None:
    p_sched, p_worker, bootstrap = configs("prefill", "stream", timeout_s=1.0)
    with stack(checkpoint[0], checkpoint[1], token_budget=128, sched=p_sched, **p_worker) as (pb, pw):
        pb.client.send(requests(PROMPTS, bootstrap, 1))
        run([pb], pb.finished(*PROMPTS), what="prefill alone")
        prefill = ledger(pb)
        assert prefill.radix.leases  # kept for a destination, a while
        run([pb], lambda: not prefill.pairs and not prefill.radix.leases and pb.idle(), what="checkpoints let go")
        assert prefill.stats["gave_up"] >= 1 and healthy(pb, pw) and prefill.check() == []


def test_a_request_with_a_bootstrap_room_is_refused_by_an_engine_that_is_not_a_pd_engine(
        checkpoint: tuple[dict[str, Any], Path, Any]) -> None:
    with stack(checkpoint[0], checkpoint[1], token_budget=128, sched={"alloc.radix_cache": True, **CONFIG},
               **WORKER) as (b, _):
        b.client.send(requests({1: PROMPTS[1]}, "127.0.0.1:1", STEPS))
        b.run_until(b.finished(1), timeout=30)
        assert b.client.outputs[1].error is not None and "pd.mode" in b.client.outputs[1].error
        assert b.client.outputs[1].tokens == []
