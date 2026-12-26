"""Stop-string holdback across token chunks and UTF-8 byte boundaries."""
from __future__ import annotations

from typing import Any, cast

from hypothesis import given, settings, strategies as st
import pytest

from frontend.detok.unit import Stream
from tests.framework.formal.replay import controls, trace


class UTF8:
    stop_token_ids = [256]

    @staticmethod
    def decode(tokens: list[int]) -> str:
        return bytes(tokens).decode(errors="replace")


@settings(max_examples=200, deadline=None)
@given(st.lists(st.text("ab中🙂", max_size=5), min_size=1, max_size=12),
       st.lists(st.text("ab中🙂", min_size=1, max_size=5), max_size=4), st.booleans())
def test_holdback_is_longest_proper_stop_prefix(chunks: list[str], stops: list[str], bytewise: bool) -> None:
    stream = Stream(cast(Any, UTF8()), stops)
    sent, emitted = b"", ""
    blocks = [s.encode() for s in chunks]
    if bytewise:
        blocks = [bytes([x]) for x in b"".join(blocks)]
    for block in [*blocks, None]:
        final = block is None
        sent += block or b""
        before = stream.status.read_offset
        piece = stream.push([256] if final else list(block or b""), final=final)
        emitted += piece.text
        assert 0 <= stream.status.surr_offset <= before <= stream.status.read_offset <= len(sent)
        text = sent.decode(errors="ignore")
        hits = [text.index(stop) for stop in stops if stop in text]
        if hits:
            assert piece.stopped and emitted == text[:min(hits)]
            break
        assert not piece.stopped
        prefixes = {s[:i] for s in stops for i in range(1, len(s))} if not final else set()
        retain = max((len(p) for p in prefixes if text.endswith(p)), default=0)
        assert emitted == text[:len(text) - retain] and stream.pending == text[len(emitted):]
    assert stream.push([97]).text == "" and stream.stopped


@pytest.mark.parametrize("case", controls("StopHold"))
def test_stop_prefix_trace(case: str) -> None:
    decoder = Stream(cast(Any, UTF8()), ["aab", "bb"])
    text = ""
    differs = False
    for state in trace("StopHold", case)[1:]:
        ids = [96+i for i in (state["x"], state["y"]) if i]
        result = decoder.push(ids, final=state["final"])
        text += result.text
        raw = bytes(decoder.status.decoded_ids).decode("ascii")
        hits = [raw.index(stop) for stop in decoder.stops if stop in raw]
        expected = raw[:min(hits)] if hits else raw
        assert text + decoder.pending == expected
        assert result.stopped == bool(hits)
        if not hits and not state["final"]:
            assert decoder.pending == next((p for p in ("aa", "a", "b") if raw.endswith(p)), "")
        differs |= (len(text), len(decoder.pending), result.stopped) != (
            state["emitted"], state["held"], state["hit"])
    assert differs == case.startswith("mutant-")
