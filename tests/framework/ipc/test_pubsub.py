"""pubsub.py: wait budget, non-blocking drain past bad frames, and non-UTF-8 topic handling.

All cases are driven through stub sockets so they do not depend on slow joiners or wall-clock
races with a real publisher.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from typing import Any, cast

import zmq
import zmq.asyncio

from core.common.messages import SchemaRegistry, encode_envelope
from core.ipc.pubsub import AsyncSubscriber, Subscriber, _decode
from tests.framework.ipc.peers import Ping, Unknown, ep, registry


def known_envelope() -> bytes:
    return encode_envelope(registry().wrap(Ping(7), ep("host-a", "agent", "events")))


def unknown_envelope() -> bytes:
    other = SchemaRegistry()
    other.register("test.unknown@1", Unknown)
    return encode_envelope(other.wrap(Unknown(1), ep("host-b", "agent", "events")))


class StubSubSocket:
    """A SUB socket with a buffered queue (returns immediately) or a pacing generator."""

    def __init__(
        self,
        messages: list[list[bytes]] | None = None,
        *,
        on_poll: Callable[[int, int], list[bytes] | None] | None = None,
    ) -> None:
        self._queue: deque[list[bytes]] = deque(messages or [])
        self._on_poll = on_poll
        self.polls = 0
        self.timeouts_ms: list[int] = []

    def setsockopt(self, option: int, value: object) -> None:
        return None

    def poll(self, timeout_ms: int, flags: int) -> int:
        self.polls += 1
        self.timeouts_ms.append(timeout_ms)
        if self._queue:
            return flags
        if self._on_poll is not None:
            msg = self._on_poll(self.polls, timeout_ms)
            if msg is not None:
                self._queue.append(msg)
                return flags
        return 0

    def recv_multipart(self) -> list[bytes]:
        return self._queue.popleft()


class StubAsyncSubSocket:
    """A SUB socket that hands out one multipart message per read, in order."""

    def __init__(self, messages: list[list[bytes]]) -> None:
        self._messages = messages
        self.reads = 0

    def setsockopt(self, option: int, value: object) -> None:
        return None

    async def recv_multipart(self) -> list[bytes]:
        message = self._messages[min(self.reads, len(self._messages) - 1)]
        self.reads += 1
        return message


class StubContext:
    def __init__(self, sock: object) -> None:
        self._sock = sock

    def socket(self, kind: int) -> Any:
        return self._sock


def subscriber(sock: StubSubSocket) -> Subscriber:
    return Subscriber(cast("zmq.Context[zmq.Socket[bytes]]", StubContext(sock)), registry())


def test_recv_spends_one_budget_however_many_messages_it_skips() -> None:
    """A stream of unknown-schema messages must not re-arm the timeout for every skipped one."""
    bad = [b"heartbeat.host-b", unknown_envelope()]

    def arrive(poll_no: int, timeout_ms: int) -> list[bytes] | None:
        if poll_no > 200:
            return None
        time.sleep(min(timeout_ms / 1000, 0.005))
        return bad

    sock = StubSubSocket(on_poll=arrive)
    sub = subscriber(sock)
    started = time.monotonic()
    got = sub.recv(timeout_s=0.05)
    elapsed = time.monotonic() - started
    assert got is None
    assert sock.polls >= 2
    assert elapsed < 0.2, f"recv waited {elapsed:.3f}s for a 0.05s budget"


def test_recv_zero_timeout_drains_bad_messages_to_reach_valid_message() -> None:
    """Non-blocking ``recv(0.0)`` must keep draining past bad messages while the socket is readable."""
    sock = StubSubSocket(
        [
            [b"\xff", known_envelope()],
            [b"heartbeat.host-b", unknown_envelope()],
            [b"heartbeat.host-a", known_envelope()],
        ]
    )
    sub = subscriber(sock)
    assert sub.recv(timeout_s=0.0) == ("heartbeat.host-a", Ping(7))
    assert sock.timeouts_ms == [0, 0, 0]
    assert sub.recv(timeout_s=0.0) is None


def test_recv_positive_timeout_skips_bad_message_and_returns_next_valid_message() -> None:
    """Skipping a corrupt frame must immediately read the next buffered valid frame without sleeping."""
    sock = StubSubSocket(
        [
            [b"\xff", known_envelope()],
            [b"heartbeat.host-a", known_envelope()],
        ]
    )
    sub = subscriber(sock)
    started = time.monotonic()
    got = sub.recv(timeout_s=0.05)
    elapsed = time.monotonic() - started
    assert got == ("heartbeat.host-a", Ping(7))
    assert sock.polls == 2
    assert elapsed < 0.02, f"expected immediate read, took {elapsed:.3f}s"


def test_recv_sub_millisecond_timeout_does_not_truncate_to_zero() -> None:
    """A positive <1ms timeout must round up to at least 1ms instead of truncating to 0."""
    sock = StubSubSocket()
    sub = subscriber(sock)
    assert sub.recv(timeout_s=0.0005) is None
    assert sock.timeouts_ms == [1]


def test_a_topic_frame_that_is_not_utf8_is_rejected_not_raised() -> None:
    assert _decode(registry(), [b"\xff", known_envelope()]) is None


def test_async_recv_skips_a_bad_topic_frame_and_returns_the_next_message() -> None:
    async def main() -> None:
        sock = StubAsyncSubSocket([[b"\xff", known_envelope()], [b"heartbeat.host-a", known_envelope()]])
        sub = AsyncSubscriber(cast("zmq.asyncio.Context", StubContext(sock)), registry())
        assert await sub.recv() == ("heartbeat.host-a", Ping(7))
        assert sock.reads == 2

    asyncio.run(main())
