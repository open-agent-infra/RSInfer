"""Prefill/decode disaggregation (doc/specs/2026-11-27-pd-disaggregation.md) through two whole engines
on the CPU and the router, started as an operator starts them (``deploy/rsinfer.py serve
--disaggregation-mode ...``, ``deploy/pd_router.py``), with the small random-weight Qwen3.8 and word
tokenizer of ``test_m2a.py``: text through the router, streamed or not, equals what HF's model computes,
greedy; the decode engine took each long prompt's checkpoint from the prefill engine."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from tests.scenarios.deploy import cli, free_port, post, routed, served
from tests.units.support.tokenizer import save_tokenizer
from tests.units.support.worker import hf_greedy, tiny_config

VOCAB = 300
LONG = " ".join(f"w{i}" for i in range(1, 81))
"""80 tokens: the decode engine starts from the prefill engine's checkpoint at 64 (the GDN grid)."""
SHORT = "w5 w6 w7"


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
        "--seed", "3")
    return root / "ckpt"


def reference(model: Path) -> Qwen3_5ForCausalLM:
    hf = Qwen3_5ForCausalLM(tiny_config(vocab_size=VOCAB)).eval()
    weights = {name.replace("model.language_model.", "model."): t for file in sorted(model.glob("*.safetensors"))
               for name, t in load_file(str(file)).items() if "visual" not in name and not name.startswith("mtp")}
    missing, unexpected = hf.load_state_dict(weights, strict=False)
    assert not unexpected and all("rotary" in m for m in missing), (missing, unexpected)
    return hf


def expected(hf: Qwen3_5ForCausalLM, tok: Any, prompt: str, max_tokens: int) -> str:
    out, _ = hf_greedy(hf, list(tok.encode(prompt)), max_tokens)
    stops = {0, int(tok.eos_token_id)}
    cut = next((i for i, t in enumerate(out) if t in stops), None)
    return str(tok.decode(out[:cut], skip_special_tokens=True))


def streamed(url: str, body: dict[str, Any]) -> str:
    req = urllib.request.Request(url, data=json.dumps({**body, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    text: list[str] = []
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                frame = json.loads(line[6:])
                assert "error" not in frame, frame
                text.append(frame["choices"][0].get("text") or "")
    return "".join(text)


@pytest.mark.timeout(300)
def test_text_through_the_router_follows_hf_and_the_decode_engine_takes_the_prefill_engines_checkpoint(
        model: Path, tokenizer: Path, tmp_path: Path) -> None:
    tok = AutoTokenizer.from_pretrained(str(tokenizer))
    hf = reference(model)
    common = ["--model", str(model), "--tokenizer", str(tokenizer), "--device", "cpu", "--dtype", "f32",
              "--conv-dtype", "f32", "--page-size", "4", "--max-rows", "8", "--max-context", "128",
              "--token-budget", "128", "--cpu-bytes", str(4 << 20), "--timeout", "120"]
    bootstrap = free_port()
    prefill = [*common, "--disaggregation-mode", "prefill", "--disaggregation-bootstrap-port", str(bootstrap),
               "--disaggregation-bootstrap-host", "127.0.0.1", "--disaggregation-transfer-port", str(free_port()),
               "--disaggregation-transfer-host", "127.0.0.1"]
    # A checkpoint that does not come would hold a request this long: the test would time out first.
    decode = [*common, "--disaggregation-mode", "decode", "--disaggregation-bootstrap-port", str(free_port()),
              "--disaggregation-bootstrap-host", "127.0.0.1", "--disaggregation-transfer-port", str(free_port()),
              "--disaggregation-transfer-host", "127.0.0.1", "--disaggregation-timeout", "600"]
    body: dict[str, Any] = {"model": "Qwen3.8-27B", "max_tokens": 12, "temperature": 0.0}
    with served(tmp_path / "prefill", *prefill) as p, served(tmp_path / "decode", *decode) as d, \
            routed(p, d, f"127.0.0.1:{bootstrap}", tmp_path / "router.log") as url:
        for prompt in (LONG, SHORT, f"{LONG} w99"):
            got = post(url + "/v1/completions", {**body, "prompt": prompt})
            assert got["choices"][0]["text"] == expected(hf, tok, prompt, 12), prompt
        assert streamed(url + "/v1/completions", {**body, "prompt": f"w3 {LONG}"}) == expected(hf, tok, f"w3 {LONG}", 12)
    [sched] = (tmp_path / "decode").glob("**/sched-*/log")  # the scheduler host's stderr; its last line at unload
    log = sched.read_text()
    counts = re.findall(r"core\.state\.alloc: pd: decode: paired (\d+), sent \d+, received (\d+), failed (\d+), "
                        r"gave_up (\d+)", log)
    assert counts, log[-4000:]
    paired, received, failed, gave_up = map(int, counts[-1])
    assert paired == 4 and received >= 2 and failed == gave_up == 0, counts[-1]  # the short prompt and a cached one: local
    assert "computes its prompt" not in log
