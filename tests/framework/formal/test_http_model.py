"""Interleave the HTTP loop, drain observer and request writer at protocol boundaries."""
from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from typing import Any, cast

from fastapi import HTTPException
import pytest
from starlette.requests import ClientDisconnect

from core.common.ids import HostId
from core.contracts.columns import Column
from core.contracts.requests import NewRequest, Requests, TokenEvents
from core.ipc.stream import StreamAddress
from frontend.http import api
from frontend.http.api import Gate, OpenAICompletionRequest, RequestState, create_app
from frontend.transport import CancelledAfterSend, SchedulerGeneration, StepChannel
from tests.framework.formal.replay import controls, trace
from tests.framework.formal.serving import Wire, manager


def request() -> OpenAICompletionRequest:
    return OpenAICompletionRequest(model="m", prompt="hello", stream=True)


def test_gate_read_interrupted_by_publish_and_leave() -> None:
    m = manager(Wire())
    m.entering = 1  # request has already seen the open gate
    gate = Gate(m)
    gate.start_drain({"mode": "wait"})

    class Interrupt(dict[int, RequestState]):
        def __len__(self) -> int:
            n = super().__len__()
            if not n:
                self[1] = RequestState(m.detokenizer.open(), 1, "v")
                m.entering -= 1
            return n

    m.states = Interrupt()
    assert not gate.drained()
    assert m.entering == 0 and 1 in m.states


@pytest.mark.parametrize("case", controls("HttpGate", witnesses_only=True))
def test_gate_interleavings(case: str) -> None:
    states = trace("HttpGate", case)
    m = manager(Wire(), states[0]["paused"])
    gate = Gate(m)
    for a, b in zip(states, states[1:]):
        m.paused = lambda: b["paused"]
        if b["host"] == 1 and not a["host"]:
            gate.start_drain({"mode": "wait"})
        if b["http"] != a["http"]:
            if a["http"] == 1:
                assert m.closed() != b["admitted"]
            if b["http"] == 3:
                m.states[1] = RequestState(m.detokenizer.open(), 1, "v")
            if b["http"] == 6:
                m.forget(1)
            m.entering = b["entering"]
        if b["host"] == 3 and a["host"] != 3:
            assert gate.drained()
        assert len(m.states) == b["live"]
    if states[-1]["live"]:
        assert not gate.drained()
        m.forget(1)
    assert m.open_requests() == 0


@pytest.mark.parametrize("cancel", [False, True])
def test_request_in_send_survives_gate_close_until_its_owner_leaves(cancel: bool) -> None:
    async def run() -> None:
        wire = Wire()
        m = manager(wire, paused=True)
        gate = Gate(m)
        with pytest.raises(HTTPException) as refused:
            await m.submit(request(), chat=False)
        assert refused.value.status_code == 503 and not m.entering
        m.paused = lambda: False
        task = asyncio.create_task(m.submit(request(), chat=False))
        await wire.accepted.wait()
        assert m.entering == 1 and m.states[1].incarnation is None
        with pytest.raises(RuntimeError, match="open request"):
            gate.start_drain({"mode": "refuse"})
        with pytest.raises(HTTPException) as closed:
            await m.submit(request(), chat=False)
        assert closed.value.status_code == 503 and not gate.drained()
        if cancel:
            task.cancel()
            with pytest.raises(CancelledAfterSend):
                await task
            assert wire.aborted == [1]
        else:
            wire.incarnation += 1
            m._end_replaced()
            assert not m.states[1].finished
            wire.resume.set()
            uid = await task
            assert not gate.drained()
            reply = await anext(m.wait_for_ack(uid))
            assert reply.finished and reply.error and "replaced" in reply.error
            m.forget(uid)
        assert gate.drained() and not m.ack_map and not m.event_map
        gate.abort()
        assert not m.closed()

    asyncio.run(asyncio.wait_for(run(), 5))


def test_watchdog_waits_for_send_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        wire = Wire()
        m = manager(wire)
        task = asyncio.create_task(m.submit(request(), chat=False))
        await wire.accepted.wait()
        m.states[1].last_active -= 10
        ticks = 0

        async def one_tick(delay: float) -> None:
            nonlocal ticks
            ticks += 1
            if ticks > 1:
                raise asyncio.CancelledError

        # Take one watchdog pass with a published state and an unacknowledged send.
        monkeypatch.setattr(api, "asyncio", SimpleNamespace(sleep=one_tick))
        try:
            with pytest.raises(asyncio.CancelledError):
                await m._watchdog()
            assert not m.states[1].finished and not wire.aborted and not m.ack_map[1]
        finally:
            wire.resume.set()
            await task
        ticks = 0
        with pytest.raises(asyncio.CancelledError):
            await m._watchdog()
        assert wire.aborted == [1] and m.states[1].finished
        assert len(m.ack_map[1]) == 1 and m.ack_map[1][0].error
        m.forget(1)

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize("cut", ["headers", "body", "watchdog", "legacy", "finish"])
def test_disconnect_and_timeout_release_gate(cut: str) -> None:
    async def run() -> None:
        wire = Wire()
        wire.resume.set()
        m = manager(wire)
        app = create_app(m)
        gate = Gate(m)
        headers = asyncio.Event()
        chunks: list[bytes] = []
        received = False

        async def receive() -> dict[str, Any]:
            nonlocal received
            if received:
                await headers.wait()
                return {"type": "http.disconnect"}
            received = True
            return {"type": "http.request", "body": request().model_dump_json().encode()}

        async def send(message: Any) -> None:
            if message["type"] == "http.response.start":
                assert message["status"] == 200 and m.states
                gate.start_drain({"mode": "wait"})
                assert not gate.drained()
                headers.set()
                if cut == "legacy":
                    await asyncio.Event().wait()  # cancelled by the ASGI disconnect listener
                if cut == "headers":
                    raise OSError("peer closed before first iteration")
                if cut in ("body", "finish"):
                    await m.deliver(1, TokenEvents("v", Column.of("i64", [1]), Column.of("i32", [0, 1]),
                                                   Column.of("i64", [80]), {1: "length"} if cut == "finish" else {}))
            elif cut == "body":
                raise OSError("peer closed after yield")
            else:
                chunks.append(message["body"])

        scope: Any = dict(type="http", method="POST", path="/v1/completions", query_string=b"",
                          headers=[(b"content-type", b"application/json")],
                          asgi={"spec_version": "2.3" if cut == "legacy" else "2.4"})
        watchdog = asyncio.create_task(m._watchdog()) if cut == "watchdog" else None
        try:
            if cut in ("headers", "body"):
                with pytest.raises(ClientDisconnect):
                    await app(scope, receive, send)
            else:
                await app(scope, receive, send)
                if cut != "legacy":
                    data = b"".join(chunks)
                    assert (b"timed out" if cut == "watchdog" else b'"length"') in data and b"[DONE]" in data
            assert gate.drained() and not m.ack_map and not m.event_map
            assert wire.aborted == ([] if cut == "finish" else [1])
        finally:
            if watchdog is not None:
                watchdog.cancel()
                await asyncio.gather(watchdog, return_exceptions=True)

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize("before", [False, True])
def test_io_write_and_cancellation_are_linearized(before: bool) -> None:
    async def run() -> None:
        entered, release = Event(), Event()
        address = StreamAddress(HostId("local"), "endpoint")

        class Writer:
            def write(self, data: bytes, timeout: float) -> bool:
                entered.set()
                assert release.wait(2)
                return True

        writer: Any = Writer()
        writer.address = address
        channel = StepChannel(address.host, cast(Any, SimpleNamespace(address=address)), cast(Any, None))
        channel.writer = writer
        req = Requests(new=[NewRequest(9, Column.of("i64", [1]))])
        task = asyncio.create_task(channel.send(req))
        await asyncio.sleep(0)
        pending = channel._outbox.get_nowait()
        if before:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            channel._flush(deque([pending]))
            assert not entered.is_set() and channel._outbox.empty()
        else:
            with ThreadPoolExecutor(2) as pool:
                write = pool.submit(channel._flush, deque([pending]))
                assert entered.wait(2) and pending.lock.locked()
                cancel = pool.submit(pending.cancel)
                release.set()
                write.result()
                assert cancel.result() == 0
            task.cancel()
            with pytest.raises(CancelledAfterSend) as info:
                await task
            assert info.value.incarnation == 0
            assert [a.request for a in channel._outbox.get_nowait().requests.abort] == [9]
            assert channel.sequence == 1 and channel._outbox.empty()

    asyncio.run(run())


@pytest.mark.parametrize("case", controls("SendLock", witnesses_only=True))
def test_send_ownership_projection(case: str) -> None:
    end = trace("SendLock", case)[-1]

    async def run() -> None:
        address = StreamAddress(HostId("local"), "requests")
        channel = StepChannel(address.host, cast(Any, SimpleNamespace(address=address)), cast(Any, None),
                              generation=SchedulerGeneration(address, 7))
        channel.writer = cast(Any, SimpleNamespace(address=address, write=lambda *_a, **_kw: True))
        task = asyncio.create_task(channel.send(Requests(new=[NewRequest(3, Column.of("i64", [2]))])))
        await asyncio.sleep(0)
        item = channel._outbox.get_nowait()
        pending = deque([item])
        if end["client"] == "expired":
            item.deadline = 0
            channel._flush(pending)
            assert await task is None
        else:
            if end["wrote"]:
                channel._flush(pending)
            task.cancel()
            with pytest.raises(asyncio.CancelledError) as caught:
                await task
            if end["client"] == "after":
                assert isinstance(caught.value, CancelledAfterSend) and caught.value.incarnation == 7
            channel._flush(pending)
        assert not pending and channel.sequence == int(end["wrote"])
        assert item.cancelled == end["cancel"] and (item.sent_to is not None) == end["receipt"]
        assert channel._outbox.empty() != end["abort"]
        if end["abort"]:
            assert [r.request for r in channel._outbox.get_nowait().requests.abort] == [3]

    asyncio.run(run())
