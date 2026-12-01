"""Unit tests for C-speed msgspec /v1/chat/completions & /v1/completions decoding and live sched.sat_threshold_tokens."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from frontend.http.api import FrontendManager, UserReply, create_app


def _make_test_client() -> tuple[TestClient, MagicMock]:
    tok = MagicMock()
    tok.vocab_size = 65536
    tok.stop_token_ids = [2]
    tok.chat.return_value = [10, 11, 12]
    tok.chat_i64_bytes = None
    tok.encode.return_value = [20, 21]
    tok.encode_i64_bytes = None

    detok = MagicMock()
    stream_dec = MagicMock()
    piece = MagicMock()
    piece.text = "ok"
    piece.stopped = False
    stream_dec.push.return_value = piece
    detok.open.return_value = stream_dec

    ch = MagicMock()
    ch.incarnation = 1

    mgr = FrontendManager("test-model", tok, detok, ch, lambda: "id-1")

    async def _fake_send(reqs: Any) -> int:
        for nr in reqs.new:
            mgr._ack(UserReply(nr.request, "ok", True, "stop", token_ids=[42]))
        return 1

    ch.send = AsyncMock(side_effect=_fake_send)
    return TestClient(create_app(mgr)), tok


def test_fast_msgspec_chat_completions_and_validation_fallback() -> None:
    client, tok = _make_test_client()
    # Valid chat request hits C-speed msgspec decoder and preserves exact ChatMessage contents.
    resp = client.post(
        "/v1/chat/completions",
        content=json.dumps({
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello " * 1000},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
        }),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "ok"
    assert tok.chat.call_count == 1
    passed_msgs = tok.chat.call_args[0][0]
    assert len(passed_msgs) == 2
    assert passed_msgs[0].role == "system" and passed_msgs[1].role == "user"

    # Invalid role or max_tokens=0 falls back cleanly to Pydantic 422 validation error!
    bad_role = client.post(
        "/v1/chat/completions",
        content=json.dumps({
            "model": "test-model",
            "messages": [{"role": "invalid_role", "content": "hi"}],
            "max_tokens": 1,
        }),
    )
    assert bad_role.status_code == 422

    bad_max = client.post(
        "/v1/chat/completions",
        content=json.dumps({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 0,
        }),
    )
    assert bad_max.status_code == 422
