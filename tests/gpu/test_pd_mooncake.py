"""Prefill/decode disaggregation with Mooncake's Transfer Engine (doc/specs/2026-11-27-pd-disaggregation.md):
a prefill engine, a decode engine and the router, started as an operator starts them (``deploy/rsinfer.py
serve --disaggregation-mode ...``, ``deploy/pd_router.py``; a small random-weight Qwen3.8, fp32), on the
GPU and on the CPU. Text through the router equals what one engine without disaggregation generates; the
decode engine took the long prompts' checkpoints from the prefill engine, device memory to device memory
(``--disaggregation-transfer-backend mooncake``, TCP), with no failure and no timeout.

Manual (``tests/gpu`` is not collected by default): the ``mooncake`` package next to the Python running
the tests; the GPU case needs a GPU. Each engine takes 12% of the GPU's memory.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.scenarios.deploy import cli, free_port, post, routed, served
from tests.units.support.tokenizer import save_tokenizer
from tests.units.support.worker import tiny_config

VOCAB = 300
PREFIX = " ".join(f"w{(7 * i) % 290 + 5}" for i in range(140))
PROMPTS = {"a": PREFIX + " w1 w2 w3", "b": " ".join(f"w{(11 * i) % 290 + 5}" for i in range(200)), "short": "w5 w6 w7",
           "a2": PREFIX + " w9 w9"}
"""``a`` and ``b`` hand off at 128 and 192; ``short`` is computed by both engines; ``a2`` may find ``a``'s
checkpoint in the decode engine's own cache."""


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_tokenizer(tmp_path_factory.mktemp("tokenizer"), VOCAB, eos_in_config=False)


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("pd")
    src = root / "config"
    src.mkdir()
    text = {**tiny_config(vocab_size=VOCAB).to_dict(), "model_type": "qwen3_5_text"}
    src.joinpath("config.json").write_text(json.dumps(
        {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "eos_token_id": 0,
         "text_config": text}))
    cli("checkpoint", "--config", str(src), "--out", str(root / "ckpt"), "--dtype", "f32", "--device", "cpu",
        "--seed", "5")
    return root / "ckpt"


def args(model: Path, tokenizer: Path, device: str, *more: str) -> list[str]:
    return ["--model", str(model), "--tokenizer", str(tokenizer), "--device", device, "--dtype", "f32", "--conv-dtype",
            "f32", "--page-size", "4", "--max-rows", "8", "--max-context", "256", "--token-budget", "64",
            "--cpu-bytes", str(16 << 20), "--mem-fraction", "0.12", "--timeout", "300", *more]


def paired(mode: str, bootstrap: int, backend: str) -> list[str]:
    return ["--disaggregation-mode", mode, "--disaggregation-bootstrap-port", str(bootstrap),
            "--disaggregation-bootstrap-host", "127.0.0.1", "--disaggregation-transfer-port", str(free_port()),
            "--disaggregation-transfer-host", "127.0.0.1", "--disaggregation-transfer-backend", backend,
            "--disaggregation-timeout", "600"]


def complete(url: str, prompt: str) -> str:
    got = post(url + "/v1/completions", {"model": "Qwen3.8-27B", "prompt": prompt, "max_tokens": 12, "temperature": 0.0})
    return str(got["choices"][0]["text"])


def counts(run: Path, mode: str) -> tuple[int, ...]:
    [log] = run.glob("**/sched-*/log")
    found = re.findall(rf"core\.state\.alloc: pd: {mode}: paired (\d+), sent (\d+), received (\d+), failed (\d+), "
                       r"gave_up (\d+)", log.read_text())
    assert found, log.read_text()[-4000:]
    return tuple(map(int, found[-1]))


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(("device", "backend"), [("cuda", "mooncake"), ("cuda", "stream"), ("cpu", "mooncake")])
def test_the_decode_engine_takes_the_prefill_engines_checkpoints_and_generates_what_one_engine_does(
        model: Path, tokenizer: Path, tmp_path: Path, device: str, backend: str) -> None:
    with served(tmp_path / "alone", *args(model, tokenizer, device)) as url:
        want = {name: complete(url, p) for name, p in PROMPTS.items()}
    bootstrap = free_port()
    with served(tmp_path / "prefill", *args(model, tokenizer, device, *paired("prefill", bootstrap, backend))) as p, \
            served(tmp_path / "decode", *args(model, tokenizer, device, *paired("decode", free_port(), backend))) as d, \
            routed(p, d, f"127.0.0.1:{bootstrap}", tmp_path / "router.log") as url:
        got = {name: complete(url, prompt) for name, prompt in PROMPTS.items()}
    assert got == want
    paired_d, _, received, failed_d, gave_up_d = counts(tmp_path / "decode", "decode")
    paired_p, sent, _, failed_p, _ = counts(tmp_path / "prefill", "prefill")
    assert paired_d == paired_p == len(PROMPTS) and received >= 2 and sent >= received
    assert failed_d == failed_p == gave_up_d == 0
