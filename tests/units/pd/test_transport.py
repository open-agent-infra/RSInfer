"""The workers' end of prefill/decode disaggregation (``state.host_cache.pd``, doc/specs/2026-11-27-pd-disaggregation.md):
a checkpoint's items land in the items a decode worker expects, byte for byte, over ZMQ (``stream``) or
read by the decode worker out of the prefill worker's memory with Mooncake's Transfer Engine (``mooncake``,
a fake here). What comes before its ``pd_expect`` waits for it, what comes for a pair given up is dropped
or refused, the decode worker answers only once nothing writes its items any more and never uses a read
that may have raced the prefill side letting its pages go, and a checkpoint of other weights is never
taken."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import msgspec
import pytest
import torch

from core.contracts.cache import Command, Reply
from state.host_cache import pd as pd_module
from state.host_cache.cache_service import HostCacheService, Settings
from state.host_cache.pd import PdSettings, PdTransport
from tests.units.hicache.support import DECLS, Pipe, Store, Weights, replies, stores
from tests.units.pd import fake_transfer_engine

KV, GDN = "kv.paged", "gdn.slots"
SRC_PAGES, SRC_SLOT = [1, 2, 3, 6], 1
DST_PAGES, DST_SLOT = [7, 8, 12, 13], 3


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Worker:
    def __init__(self, backend: str, *, abort_timeout_s: float = 30.0, clock: Callable[[], float] = time.monotonic,
                 weights: str = "1:/ckpt") -> None:
        self.commands, self.answers = Pipe(), Pipe()
        self.stores = stores()
        self.weights = Weights(weights)
        pd = PdTransport(PdSettings(backend, "127.0.0.1", "127.0.0.1", _port(), abort_timeout_s=abort_timeout_s), 0,
                         clock=clock)
        self.service = HostCacheService(Settings(0, 0.5, "ns"), self.weights, self.commands, self.answers, pd=pd)
        self.service.attach_stores(self.stores, DECLS, lambda: None)
        self.pd = pd
        self.next_id = 0

    @property
    def endpoints(self) -> str:
        """This worker as a one-rank engine's endpoint list (``Command.endpoint``)."""
        assert self.service.attached is not None
        return msgspec.json.encode([self.pd.endpoint(self.service.attached, self.service.weights_version)]).decode()

    def send(self, operation: Any, **fields: Any) -> int:
        self.next_id += 1
        self.commands.write(msgspec.msgpack.encode(Command("", operation, self.next_id, **fields)))
        return self.next_id

    def replies(self) -> dict[int, Reply]:
        return {r.request_id: r for r in replies(self.answers)}


@contextmanager
def pair(backend: str, *, prefill_weights: str = "1:/ckpt", **kw: Any) -> Generator[tuple[Worker, Worker]]:
    prefill, decode = Worker(backend, weights=prefill_weights, **kw), Worker(backend, **kw)
    decode.next_id = 1000  # request ids of the two never meet
    try:
        yield prefill, decode
    finally:
        prefill.service.close()
        decode.service.close()


def fill(src: dict[str, Store], dst: dict[str, Store]) -> None:
    for i, p in enumerate(SRC_PAGES):
        src[KV].fill(p, 10.0 * (i + 1))
    src[GDN].fill(SRC_SLOT, 42.0)
    for p in DST_PAGES:
        dst[KV].fill(p, -1.0)
    dst[GDN].fill(DST_SLOT, -2.0)


def copied(src: dict[str, Store], dst: dict[str, Store], pages: list[int] = DST_PAGES, slot: int = DST_SLOT) -> bool:
    same = [torch.equal(a, b) for sp, dp in zip(SRC_PAGES, pages, strict=True)
            for a, b in zip(src[KV].item(sp), dst[KV].item(dp), strict=True)]
    same += [torch.equal(a, b) for a, b in zip(src[GDN].item(SRC_SLOT), dst[GDN].item(slot), strict=True)]
    return all(same)


def untouched(dst: dict[str, Store]) -> bool:
    fresh = stores()
    for p in DST_PAGES:
        fresh[KV].fill(p, -1.0)
    fresh[GDN].fill(DST_SLOT, -2.0)
    return all(torch.equal(a, b) for p in DST_PAGES for a, b in zip(fresh[KV].item(p), dst[KV].item(p), strict=True)) \
        and all(torch.equal(a, b) for a, b in zip(fresh[GDN].item(DST_SLOT), dst[GDN].item(DST_SLOT), strict=True))


def run(workers: list[Worker], until: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not until():
        assert time.monotonic() < deadline, "timed out"
        for w in workers:
            w.service.poll()
        time.sleep(0.001)


def answered(prefill: Worker, decode: Worker, *wanted: int) -> tuple[dict[int, Reply], dict[int, Reply]]:
    """Both workers polled until ``wanted`` requests (of either) are answered; the answers of each."""
    got_p: dict[int, Reply] = {}
    got_d: dict[int, Reply] = {}

    def done() -> bool:
        got_p.update(prefill.replies())
        got_d.update(decode.replies())
        return all(w in got_p or w in got_d for w in wanted)
    run([prefill, decode], done)
    return got_p, got_d


def expect(decode: Worker, room: int = 7, endpoint: str | None = None, pages: list[int] = DST_PAGES,
           slot: int = DST_SLOT) -> int:
    return decode.send("pd_expect", room=room, items={KV: pages, GDN: [slot]},
                       endpoint=decode.endpoints if endpoint is None else endpoint)


def send(prefill: Worker, decode: Worker, room: int = 7, endpoint: str | None = None, pages: list[int] = DST_PAGES,
         slot: int = DST_SLOT) -> int:
    return prefill.send("pd_send", room=room, endpoint=decode.endpoints if endpoint is None else endpoint,
                        items={KV: SRC_PAGES, GDN: [SRC_SLOT]}, dst_items={KV: pages, GDN: [slot]})


class Gate:
    """Holds a call on the I/O thread back until opened."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, owner: Any, name: str) -> None:
        self.open = threading.Event()
        self.entered = threading.Event()
        real = getattr(owner, name)

        def held(*args: Any) -> Any:
            self.entered.set()
            assert self.open.wait(30)
            return real(*args)
        monkeypatch.setattr(owner, name, held)


@pytest.mark.parametrize("backend", ["stream", "mooncake"])
def test_a_checkpoint_lands_in_the_decode_workers_items_byte_for_byte(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    fabric = fake_transfer_engine.install(monkeypatch)
    with pair(backend) as (prefill, decode):
        fill(prefill.stores, decode.stores)
        e = expect(decode)
        decode.service.poll()  # the decode worker expects it before anything comes
        s = send(prefill, decode)
        got_p, got_d = answered(prefill, decode, s, e)
        assert got_p[s].ok and got_d[e].ok, (got_p[s].error, got_d[e].error)
        assert copied(prefill.stores, decode.stores)
        assert prefill.pd.stats["sent"] == 1 and decode.pd.stats["received"] == 1
        assert not prefill.pd.busy and not decode.pd.busy
        if backend == "mooncake":  # one-sided reads of the prefill worker's memory, runs adjacent on both sides
            assert fabric.reads and all(session == prefill.pd.session for session, _ in fabric.reads)


@pytest.mark.parametrize("backend", ["stream", "mooncake"])
def test_what_comes_before_the_expect_waits_for_it(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The decode scheduler tells its worker and the prefill engine at once: the prefill worker may be first."""
    fake_transfer_engine.install(monkeypatch)
    with pair(backend) as (prefill, decode):
        fill(prefill.stores, decode.stores)
        endpoints = decode.endpoints
        s = send(prefill, decode)
        run([prefill, decode], lambda: bool(decode.pd.early))
        e = expect(decode, endpoint=endpoints)
        got_p, got_d = answered(prefill, decode, s, e)
        assert got_p[s].ok and got_d[e].ok, (got_p[s].error, got_d[e].error)
        assert copied(prefill.stores, decode.stores) and not decode.pd.early


@pytest.mark.parametrize("backend", ["stream", "mooncake"])
def test_after_a_cancel_nothing_more_is_written(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_transfer_engine.install(monkeypatch)
    with pair(backend) as (prefill, decode):
        fill(prefill.stores, decode.stores)
        e = expect(decode)
        c = decode.send("pd_cancel", room=7)
        _, got_d = answered(prefill, decode, e, c)
        assert not got_d[e].ok and got_d[e].error == "cancelled" and got_d[c].ok
        s = send(prefill, decode)
        got_p, _ = answered(prefill, decode, s)
        for _ in range(20):
            prefill.service.poll()
            decode.service.poll()
        assert untouched(decode.stores) and not decode.pd.busy
        if backend == "mooncake":
            assert not got_p[s].ok and not prefill.pd.busy  # refused at once: the prefill side keeps nothing


def test_the_worker_loops_do_not_wait_for_host_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allocating a host buffer and copying a received checkpoint into one take time in proportion to the
    checkpoint: they run on the transport's I/O thread while both workers' loops go on."""
    gate = Gate(monkeypatch, pd_module, "_host_buffer")
    with pair("stream") as (prefill, decode):
        fill(prefill.stores, decode.stores)
        e = expect(decode)
        decode.service.poll()
        s = send(prefill, decode)
        prefill.service.poll()
        assert gate.entered.wait(5)
        longest = 0.0
        for _ in range(20):
            for w in (prefill, decode):
                t = time.monotonic()
                w.service.poll()
                longest = max(longest, time.monotonic() - t)
            time.sleep(0.002)
        assert longest < 0.5
        assert not prefill.replies() and not decode.replies() and prefill.pd.sends[7].state == "alloc"
        gate.open.set()
        got_p, got_d = answered(prefill, decode, s, e)
        assert got_p[s].ok and got_d[e].ok and copied(prefill.stores, decode.stores)
        run([prefill, decode], lambda: not prefill.pd.busy)  # ZMQ let go of the buffer it sent without a copy


def test_a_cancel_while_the_data_is_staged_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = Gate(monkeypatch, pd_module, "_staged_copy")
    with pair("stream") as (prefill, decode):
        fill(prefill.stores, decode.stores)
        e = expect(decode)
        decode.service.poll()
        s = send(prefill, decode)
        run([prefill, decode], lambda: 7 in decode.pd.expects and decode.pd.expects[7].state == "stage")
        c = decode.send("pd_cancel", room=7)
        decode.service.poll()
        got_d = decode.replies()
        assert c in got_d and e not in got_d  # the cancel is answered; the items wait for the copy to end
        gate.open.set()
        run([decode], lambda: bool(got_d.update(decode.replies())) or e in got_d)
        assert not got_d[e].ok and got_d[e].error == "cancelled" and untouched(decode.stores)
        run([prefill], lambda: s in prefill.replies() or not prefill.pd.sends)


def test_a_cancel_during_a_read_waits_for_its_end_and_keeps_what_it_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """While the decode worker reads into its items they are not to be given back: the expect is answered
    once the read ended, and the items are good (the scheduler keeps them for the cache)."""
    fake_transfer_engine.install(monkeypatch)
    with pair("mooncake") as (prefill, decode):
        gate = Gate(monkeypatch, decode.pd, "_read")
        fill(prefill.stores, decode.stores)
        e = expect(decode)
        decode.service.poll()
        s = send(prefill, decode)
        run([prefill, decode], lambda: gate.entered.is_set())
        c = decode.send("pd_cancel", room=7)
        decode.service.poll()
        got_d = decode.replies()
        assert c in got_d and e not in got_d
        assert prefill.pd.sends[7].state == "offered"  # the prefill side keeps the checkpoint meanwhile
        gate.open.set()
        got_p, more = answered(prefill, decode, s, e)
        got_d.update(more)
        assert got_d[e].ok and got_p[s].ok and copied(prefill.stores, decode.stores)


def test_a_read_that_ended_too_late_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """The prefill side keeps an offered checkpoint ``pd.abort_timeout_s`` at most: a read that ended more
    than half of that after the offer was taken may have raced its pages being given to another request."""
    fake_transfer_engine.install(monkeypatch)
    now = [0.0]
    with pair("mooncake", abort_timeout_s=4.0, clock=lambda: now[0]) as (prefill, decode):
        gate = Gate(monkeypatch, decode.pd, "_read")
        fill(prefill.stores, decode.stores)
        e = expect(decode)
        decode.service.poll()
        s = send(prefill, decode)
        run([prefill, decode], lambda: gate.entered.is_set())
        now[0] = 3.0  # past half of 4 s
        gate.open.set()
        got_p, got_d = answered(prefill, decode, s, e)
        assert not got_d[e].ok and "too late" in got_d[e].error
        assert not got_p[s].ok  # told "done, not ok": the prefill scheduler tells the decode one it failed


def test_an_offer_taken_too_long_ago_is_refused_without_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    fabric = fake_transfer_engine.install(monkeypatch)
    now = [0.0]
    with pair("mooncake", abort_timeout_s=4.0, clock=lambda: now[0]) as (prefill, decode):
        fill(prefill.stores, decode.stores)
        endpoints = decode.endpoints
        s = send(prefill, decode)
        run([prefill, decode], lambda: bool(decode.pd.early))  # taken at 0, before its expect
        now[0] = 2.0  # past a quarter of 4 s: a read might not end before the prefill side lets go
        e = expect(decode, endpoint=endpoints)
        got_p, got_d = answered(prefill, decode, s, e)
        assert not got_d[e].ok and "too long ago" in got_d[e].error and not got_p[s].ok
        assert untouched(decode.stores) and not fabric.reads


def test_an_offer_nobody_reads_is_given_up_after_the_abort_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_transfer_engine.install(monkeypatch)
    now = [0.0]
    with pair("mooncake", abort_timeout_s=5.0, clock=lambda: now[0]) as (prefill, decode):
        s = send(prefill, decode)
        prefill.service.poll()  # offered; the decode worker is never polled
        assert prefill.pd.sends[7].state == "offered" and not prefill.replies()
        now[0] = 6.0
        prefill.service.poll()
        got = prefill.replies()
        assert not got[s].ok and "did not read" in got[s].error and not prefill.pd.busy


@pytest.mark.parametrize("backend", ["stream", "mooncake"])
def test_a_prefill_worker_of_other_weights_sends_nothing(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The prefill engine was refit (or runs another checkpoint): its KV is not the decode engine's."""
    fake_transfer_engine.install(monkeypatch)
    with pair(backend, prefill_weights="2:/ckpt") as (prefill, decode):
        fill(prefill.stores, decode.stores)
        s = send(prefill, decode)
        prefill.service.poll()
        got = prefill.replies()
        assert not got[s].ok and "other weights" in got[s].error and untouched(decode.stores)


@pytest.mark.parametrize("backend", ["stream", "mooncake"])
def test_a_decode_worker_refit_meanwhile_takes_nothing(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The prefill side checked the endpoint, then the decode engine's weights changed: what comes is of
    the old weights and is not taken."""
    fake_transfer_engine.install(monkeypatch)
    with pair(backend) as (prefill, decode):
        fill(prefill.stores, decode.stores)
        endpoints = decode.endpoints
        s = send(prefill, decode, endpoint=endpoints)
        run([prefill, decode], lambda: bool(decode.pd.early))
        decode.weights.version = "2:/ckpt"  # a refit
        decode.service.poll()
        e = expect(decode, endpoint=decode.endpoints)
        _, got_d = answered(prefill, decode, e, s)
        assert not got_d[e].ok and untouched(decode.stores)


def test_a_pair_whose_handling_fails_is_answered_and_the_others_go_on(monkeypatch: pytest.MonkeyPatch) -> None:
    with pair("stream") as (prefill, decode):
        real = decode.pd._staged  # pyright: ignore[reportPrivateUsage]

        def broken(room: int, e: Any, at: Any) -> Any:
            if room == 7:
                raise RuntimeError("broken")
            return real(room, e, at)
        monkeypatch.setattr(decode.pd, "_staged", broken)
        fill(prefill.stores, decode.stores)
        e7 = expect(decode, room=7)
        e8 = expect(decode, room=8, pages=[20, 21, 22, 23], slot=5)
        decode.service.poll()
        s7 = send(prefill, decode, room=7)
        s8 = send(prefill, decode, room=8, pages=[20, 21, 22, 23], slot=5)
        _, got_d = answered(prefill, decode, s7, s8, e7, e8)
        assert not got_d[e7].ok and "broken" in got_d[e7].error and untouched(decode.stores)
        assert got_d[e8].ok and copied(prefill.stores, decode.stores, [20, 21, 22, 23], 5)


def test_an_expect_for_an_endpoint_the_worker_no_longer_has_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The decode scheduler told the prefill engine an endpoint this worker no longer has (other weights,
    another layout, another address): nothing is let in, and what comes is dropped."""
    fake_transfer_engine.install(monkeypatch)
    with pair("stream") as (prefill, decode):
        fill(prefill.stores, decode.stores)
        stale = msgspec.json.encode(["{\"address\": \"tcp://elsewhere:1\"}"]).decode()
        e = expect(decode, endpoint=stale)
        decode.service.poll()
        got = decode.replies()
        assert not got[e].ok and "endpoint" in got[e].error
        s = send(prefill, decode)
        answered(prefill, decode, s)
        for _ in range(20):
            decode.service.poll()
        assert untouched(decode.stores) and not decode.pd.early


def test_a_send_to_a_decode_worker_of_another_layout_fails_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_transfer_engine.install(monkeypatch)
    with pair("stream") as (prefill, decode):
        assert decode.service.attached is not None
        endpoint = msgspec.json.decode(decode.pd.endpoint(decode.service.attached, decode.service.weights_version))
        endpoint["pages"] = "another"
        s = prefill.send("pd_send", room=7, endpoint=msgspec.json.encode([msgspec.json.encode(endpoint).decode()]).decode(),
                         items={KV: SRC_PAGES, GDN: [SRC_SLOT]}, dst_items={KV: DST_PAGES, GDN: [DST_SLOT]})
        prefill.service.poll()
        got = prefill.replies()
        assert not got[s].ok and "layout" in got[s].error
