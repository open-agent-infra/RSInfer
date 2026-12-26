"""Control traffic isolation and wire-format algebra."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, cast

from hypothesis import given, strategies as st
import msgspec
import pytest
import zmq.asyncio

from core.common.ids import Endpoint, HostId, ProcId
from core.common.messages import SchemaRegistry, encode_envelope
from core.common.result import Failed, Ok
from core.ipc import channels, pubsub, records, rpc
from core.ipc.config import IpcTunables
from core.ipc.stream import StreamAddress, TcpWriter
from tests.framework.formal.replay import controls, trace

HERE = HostId("local")
ME = Endpoint(ProcId(HERE, "test", 0), "rpc")


class Echo(msgspec.Struct, frozen=True):
    value: int


@pytest.mark.parametrize("case", controls("Reconnect", witnesses_only=True))
def test_channel_generation_trace(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    now = [0.0]
    addresses = [StreamAddress(HostId("other"), tcp=str(i)) for i in range(3)]
    endpoint = [addresses[1]]
    connected = [True]
    delivered: list[bytes] = []

    class Link(TcpWriter):
        def __init__(self, **kw: Any) -> None:
            self.live = True

        @property
        def connected(self) -> bool:
            return connected[0]

        def write(self, data: bytes, timeout: float | None = None) -> None:
            assert self.live and self.connected
            delivered.append(data)

        def abort(self) -> None:
            self.live = False

    monkeypatch.setattr(channels, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(channels, "open_writer", lambda *_args, **kw: Link(**kw))
    c = channels.ChannelWriter(cast(Any, None), HERE, IpcTunables(peer_timeout_s=2, lookup_retry_s=0),
                               lambda: endpoint[0])
    for step in trace("Reconnect", case):
        op = step["op"]
        if op == "start":
            assert c.write(b"first")
        elif op == "abandon":
            c.abandon()
            assert not c.write(b"buried")
            connected[0] = False
        elif op == "tick":
            now[0] += 1
        elif op == "lookup":
            endpoint[0] = addresses[step["addr"]]
            assert not c.write(b"pending")
            assert c.address == endpoint[0]
        elif op in ("connect", "send"):
            connected[0] = True
            assert c.write(b"accepted")
        assert c.generation == step["generation"]
    assert delivered == [b"first", b"accepted"]


@pytest.mark.parametrize("cancel", [True, False])
def test_short_call_never_drops_a_deferred_peer(cancel: bool) -> None:
    async def run() -> None:
        ctx = zmq.asyncio.Context()
        registry = SchemaRegistry()
        registry.register("echo@1", Echo)
        server = rpc.RpcServer(ctx, registry, ME, "127.0.0.1")
        client = rpc.RpcClient(ctx, registry, ME)
        arrived, release = asyncio.Event(), asyncio.Event()

        async def handler(env: Any, msg: Any) -> Any:
            if msg.value == 1:
                arrived.set()
            await release.wait()
            return Ok(msg)

        serving = asyncio.create_task(server.serve(handler))
        long = asyncio.create_task(client.call(server.address, Echo(1), timeout=5))
        try:
            await arrived.wait()
            addr = server.address
            peer = client._socks[addr]
            short = asyncio.create_task(client.call(addr, Echo(2), timeout=0 if not cancel else 5))
            if cancel:
                await asyncio.sleep(0)
                short.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await short
            else:
                assert isinstance(await short, Failed)
            assert client._socks[addr] is peer and client._waiting[addr] == set(client._pending) == {1}
            release.set()
            assert (await long).unwrap() == Echo(1)
            assert (await client.call(addr, Echo(3), timeout=1)).unwrap() == Echo(3)
            assert not client._pending and not client._waiting[addr]
            client._drop(addr)
            assert addr not in client._socks
        finally:
            server.close()
            client.close()
            serving.cancel()
            await asyncio.gather(serving, long, return_exceptions=True)
            ctx.destroy(linger=0)

    asyncio.run(asyncio.wait_for(run(), 8))


def test_deferred_reentrant_resolution_including_send_failure() -> None:
    sent = []

    def send(identity: bytes, frame: rpc.RpcFrame, result: Any) -> None:
        sent.append((identity, frame.id, result.unwrap()))
        reply.resolve(Ok(Echo(2)))
        raise ConnectionError

    reply = rpc.Deferred(cast(Any, SimpleNamespace(_send=send)), b"peer", rpc.RpcFrame("req", 9))
    with pytest.raises(ConnectionError):
        reply.resolve(Ok(Echo(1)))
    reply.resolve(Ok(Echo(3)))
    assert reply.done and sent == [(b"peer", 9, Echo(1))]


@given(st.integers(-(2**63), 2**63-1), st.binary(max_size=60))
def test_unknown_sections_and_topics_are_isolated(n: int, extra: bytes) -> None:
    b = records.RecordBuilder("echo", n).add("required", Echo(n))
    first = b.build()
    full = b.add("unknown", extra).build()
    assert list(first.sections) == ["required"]
    with pytest.raises(ValueError):
        b.add("required", Echo(1))
    record = records.decode_record(records.encode_record(full))
    assert records.read_sections(record, {"required": Echo}, {"absent": Echo}).unwrap() == {"required": Echo(n)}
    bad = records.read_sections(record, {"unknown": Echo, "missing": Echo})
    assert isinstance(bad, Failed)
    assert {d.code for d in bad.diagnostics} == {"ipc.malformed", "ipc.missing_section"}
    registry = SchemaRegistry()
    registry.register("echo@1", Echo)
    envelope = registry.wrap(Echo(n), ME, n)
    body = encode_envelope(envelope)
    assert pubsub._decode(registry, [b"topic", body]) == ("topic", Echo(n))
    for parts in [[body], [b"\xff", body], [b"x", b"\xc1"],
                  [b"x", encode_envelope(msgspec.structs.replace(envelope, schema="echo@2"))]]:
        assert pubsub._decode(registry, parts) is None


def test_prewarm_is_unique_and_hot_decode_does_not_enter_init(monkeypatch: pytest.MonkeyPatch) -> None:
    class Cold(msgspec.Struct):
        value: int

    with ThreadPoolExecutor(max_workers=8) as pool:
        decoders = list(pool.map(records.prewarm_decoder, [Cold]*32))
    assert len({id(d) for d in decoders}) == 1
    raw = records.encode_record(records.RecordBuilder("cold", 7).add("v", Cold(1)).build())
    monkeypatch.setattr(records, "_init", None)
    assert records.prewarm_decoder(records.OpenRecord) is records._OPEN_RECORD_DEC
    assert records.read_sections(records.decode_record(raw), {"v": Cold}).unwrap()["v"] == Cold(1)
