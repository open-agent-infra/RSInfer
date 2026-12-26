"""Controlled request writes with the public tokenizer and streaming decoder interfaces."""
from __future__ import annotations

import asyncio
from typing import Any, cast

from core.contracts.requests import Requests
from frontend.detok.unit import Detokenizer
from frontend.http.api import FrontendManager
from frontend.transport import CancelledAfterSend
from tests.units.frontend.support import ByteTokenizer


class Wire:
    incarnation = 0

    def __init__(self) -> None:
        self.accepted = asyncio.Event()
        self.resume = asyncio.Event()
        self.aborted: list[int] = []

    async def send(self, request: Requests) -> int:
        sent = self.incarnation
        if request.new:
            self.accepted.set()
            try:
                await self.resume.wait()
            except asyncio.CancelledError:
                self.aborted.extend(r.request for r in request.new)
                raise CancelledAfterSend(sent) from None
        self.aborted.extend(r.request for r in request.abort)
        return sent


def manager(wire: Wire, paused: bool = False) -> FrontendManager:
    tokenizer = ByteTokenizer()
    result = FrontendManager("m", tokenizer, Detokenizer(tokenizer), cast(Any, wire), lambda: "v",
                             paused=lambda: paused, response_timeout_s=0.01)
    result.uid_counter = 1
    return result
