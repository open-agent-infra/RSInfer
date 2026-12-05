"""The schedulers' end of prefill/decode disaggregation (``core.state.alloc.disagg``,
doc/specs/2026-11-27-pd-disaggregation.md), on a real radix ledger with the workers' streams in memory
and the other engine's bootstrap socket a real one: a decode request waits for its checkpoint and starts
from it, or computes its prompt itself; a prefill request sends its checkpoint where the decode engine
said once both are there, and tells it when it will not. Nothing a pair held is left behind."""

from __future__ import annotations

import socket
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import msgspec
import pytest
import zmq

from core.contracts.cache import Command, Reply
from core.contracts.state import StateDecl
from core.state.alloc.cache_client import CacheClient
from core.state.alloc.disagg import Destination, DisaggLedger, Status
from core.state.alloc.radix import GDN, KV, NOT_PAIRED, RadixLedger
from core.state.alloc.unit import JointLedger
from tests.units.hicache.support import Pipe

PAGE = 16
DECLS = [StateDecl(KV, 0, {"k": ((PAGE, 1, 8), "bf16")}, "request", tokens_per_item=PAGE),
         StateDecl(GDN, 1, {"s": ((8, 8), "f32")}, "slot")]
PROMPT = list(range(1000, 1200))
HANDOFF = 192
"""The last point of the GDN grid (64) at least one token (alloc.prefix_replay_tokens) before the end."""
ENDPOINT = "decode-worker-0"
TIMEOUT = 5.0


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Workers:
    """The engine's one worker, answering the ledger's commands when told to."""

    def __init__(self) -> None:
        self.commands, self.replies = Pipe(), Pipe()
        self.seen: list[Command] = []

    def take(self) -> list[Command]:
        out: list[Command] = []
        while (raw := self.commands.read()) is not None:
            out.append(msgspec.msgpack.decode(raw, type=Command))
        self.seen += out
        return out

    def answer(self, command: Command, ok: bool = True, *, endpoint: str = "", error: str = "") -> None:
        self.replies.write(msgspec.msgpack.encode(Reply("w", ok, command.request_id, snapshot=True, next_sequence=1,
                                                        endpoint=endpoint, error=error)))

    def answer_all(self, ok: bool = True) -> list[Command]:
        got = self.take()
        for c in got:
            self.answer(c, ok, endpoint=ENDPOINT if c.operation == "pd_endpoint" else "")
        return got


class Peer:
    """The other engine's bootstrap socket: what this one pushes to it, and a way to push to this one."""

    def __init__(self) -> None:
        self.zctx: zmq.Context[zmq.Socket[bytes]] = zmq.Context()
        self.port = _port()
        self.pull = self.zctx.socket(zmq.PULL)
        self.pull.bind(f"tcp://127.0.0.1:{self.port}")
        self.push: zmq.Socket[bytes] | None = None
        self.address = f"127.0.0.1:{self.port}"

    def got(self, led: DisaggLedger, timeout: float = 5.0) -> tuple[bytes, Any]:
        if not self.pull.poll(int(timeout * 1000)):
            raise AssertionError("nothing came")
        kind, raw = self.pull.recv_multipart()
        return kind, msgspec.msgpack.decode(raw, type=Destination if kind == b"destination" else Status)

    def nothing(self) -> bool:
        return not self.pull.poll(50)

    def tell(self, led: DisaggLedger, kind: bytes, payload: Destination | Status) -> None:
        if self.push is None:
            self.push = self.zctx.socket(zmq.PUSH)
            self.push.setsockopt(zmq.LINGER, 0)
            self.push.connect(f"tcp://{led.address}")
        self.push.send_multipart([kind, msgspec.msgpack.encode(payload)])
        deadline = time.monotonic() + 5.0
        while not led._receive():
            assert time.monotonic() < deadline, "the ledger got nothing"
            time.sleep(0.002)

    def close(self) -> None:
        self.pull.close(linger=0)
        if self.push is not None:
            self.push.close(linger=0)
        self.zctx.term()


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@contextmanager
def engine(mode: str, *, endpoint: bool = True) -> Generator[tuple[DisaggLedger, Workers, Peer, Clock]]:
    radix = RadixLedger(DECLS)
    radix.set_capacity({KV: 64, GDN: 20})
    workers, peer, clock = Workers(), Peer(), Clock()
    client = CacheClient([0], [workers.commands], [workers.replies], timeout_s=1e9, clock=clock)
    led = DisaggLedger(radix, radix, client, mode=mode, bootstrap_port=_port(),  # type: ignore[arg-type]
                       bootstrap_bind="127.0.0.1", bootstrap_host="127.0.0.1", timeout_s=TIMEOUT, clock=clock)
    try:
        if mode == "decode" and endpoint:
            workers.answer_all()
            led.poll()
            assert led.endpoints == [ENDPOINT]
        yield led, workers, peer, clock
    finally:
        led.close()
        peer.close()


def clean(led: DisaggLedger) -> bool:
    radix = led.radix
    return not led.pairs and not led.rooms and not radix.leases and not radix.holdings and radix.check() == []


def prefill_to_checkpoint(led: DisaggLedger, request: int = 1) -> None:
    """Admit, compute the whole prompt in one step and commit, as the scheduler does."""
    assert led.admit(request, PROMPT, len(PROMPT) + 8, step=0) is not None
    assert led.reserve(request, len(PROMPT), step=0) is not None
    led.retire(0)
    led.commit(request, PROMPT)


def destination(room: int, reply: str, *, length: int = HANDOFF) -> Destination:
    return Destination(room, reply, [ENDPOINT], {KV: list(range(40, 40 + length // PAGE)), GDN: [9]}, 0, length)


def test_an_engine_without_pd_mode_refuses_a_paired_request() -> None:
    assert RadixLedger(DECLS).pair(1, 1, "prefill:1", PROMPT) == NOT_PAIRED
    assert JointLedger(DECLS).pair(1, 1, "prefill:1", PROMPT) == NOT_PAIRED


def test_the_handoff_is_the_last_grid_point_before_the_replay_tokens() -> None:
    with engine("decode") as (led, *_):
        assert led._handoff(PROMPT) == HANDOFF
        assert led._handoff(PROMPT[:193]) == HANDOFF and led._handoff(PROMPT[:192]) == 128
        assert led._handoff(PROMPT[:40]) == 0


def test_a_decode_request_waits_for_its_checkpoint_and_starts_from_it() -> None:
    with engine("decode") as (led, workers, peer, _):
        assert led.pair(1, 42, peer.address, PROMPT) == ""
        assert led.defer(1, PROMPT) is True
        [expect] = workers.take()
        assert expect.operation == "pd_expect" and expect.room == 42 and expect.kv_offset == 0
        assert len(expect.items[KV]) == HANDOFF // PAGE and len(expect.items[GDN]) == 1
        assert msgspec.json.decode(expect.endpoint) == [ENDPOINT]
        kind, d = peer.got(led)
        assert kind == b"destination" and d.room == 42 and d.items == expect.items and d.length == HANDOFF
        assert d.endpoints == [ENDPOINT] and d.reply == led.address
        assert led.defer(1, PROMPT) is True and led.pending  # the worker has not answered
        workers.answer(expect)
        led.poll()
        assert led.defer(1, PROMPT) is False and led.match(1, PROMPT) == HANDOFF
        assert led.stats["received"] == 1
        got = led.admit(1, PROMPT, len(PROMPT) + 8, step=0)
        assert got is not None and got.prefix == HANDOFF
        led.release(1, 0, PROMPT)
        led.retire(0)
        assert clean(led) and led.radix.tree.match(PROMPT[:HANDOFF]).node.depth == HANDOFF


def test_a_decode_request_whose_checkpoint_does_not_come_computes_its_prompt() -> None:
    with engine("decode") as (led, workers, peer, clock):
        assert led.pair(1, 42, peer.address, PROMPT) == ""
        assert led.defer(1, PROMPT) is True
        [expect] = workers.take()
        clock.now = TIMEOUT + 1
        led.poll()
        [cancel] = workers.take()
        assert cancel.operation == "pd_cancel" and cancel.room == 42
        assert led.defer(1, PROMPT) is False and led.match(1, PROMPT) == 0
        assert led.radix.leases and led.pending  # its items stay until the worker says nothing writes them
        workers.answer(expect, False, error="cancelled")
        workers.answer(cancel)
        led.poll()
        assert not led.radix.leases and not led.pending and led.stats["gave_up"] == 1
        assert led.admit(1, PROMPT, len(PROMPT) + 8, step=0) is not None
        led.release(1, 0, PROMPT)
        led.retire(0)
        assert clean(led)


def test_a_status_from_the_prefill_engine_ends_the_wait() -> None:
    with engine("decode") as (led, workers, peer, _):
        led.pair(1, 42, peer.address, PROMPT)
        assert led.defer(1, PROMPT) is True
        [expect] = workers.take()
        peer.tell(led, b"status", Status(42, "the request ended"))
        assert led.defer(1, PROMPT) is False
        [cancel] = workers.take()
        assert cancel.operation == "pd_cancel"
        workers.answer(expect, False, error="cancelled")
        workers.answer(cancel)
        led.poll()
        led.release(1, 0)
        assert clean(led)


def test_a_checkpoint_that_came_after_the_cancel_still_enters_the_cache() -> None:
    with engine("decode") as (led, workers, peer, clock):
        led.pair(1, 42, peer.address, PROMPT)
        led.defer(1, PROMPT)
        [expect] = workers.take()
        clock.now = TIMEOUT + 1
        led.poll()
        led.release(1, 0)  # the client went away meanwhile
        workers.answer_all()
        workers.answer(expect)
        led.poll()
        assert clean(led) and led.radix.tree.match(PROMPT[:HANDOFF]).node.depth == HANDOFF


def test_a_failed_transfer_asks_the_workers_where_they_take_checkpoints_again() -> None:
    with engine("decode") as (led, workers, peer, _):
        led.pair(1, 42, peer.address, PROMPT)
        led.defer(1, PROMPT)
        [expect] = workers.take()
        workers.answer(expect, False, error="the prefill engine was told an endpoint this worker no longer has")
        led.poll()
        assert led.defer(1, PROMPT) is False and led.endpoints == []
        [ask] = workers.take()
        assert ask.operation == "pd_endpoint"
        led.release(1, 0)
        assert clean(led)


def test_before_the_workers_say_where_they_take_checkpoints_a_request_waits_then_computes() -> None:
    with engine("decode", endpoint=False) as (led, workers, peer, clock):
        led.pair(1, 42, peer.address, PROMPT)
        assert led.defer(1, PROMPT) is True
        assert [c.operation for c in workers.take()] == ["pd_endpoint"]
        clock.now = TIMEOUT + 1
        led.poll()
        assert led.defer(1, PROMPT) is False and led.stats["local"] == 1
        led.release(1, 0)
        assert clean(led)


def test_a_short_prompt_is_computed_by_both_engines() -> None:
    with engine("decode") as (led, workers, peer, _):
        assert led.pair(1, 42, peer.address, PROMPT[:40]) == ""
        assert led.defer(1, PROMPT[:40]) is False and not workers.take()
        led.release(1, 0)
        assert clean(led)


def test_a_room_is_one_pair() -> None:
    with engine("decode") as (led, _, peer, _):
        assert led.pair(1, 42, peer.address, PROMPT) == ""
        assert "in use" in led.pair(2, 42, peer.address, PROMPT)
        assert "bootstrap" in led.pair(3, 43, "", PROMPT)
        led.release(1, 0)


def test_a_prefill_engine_sends_its_checkpoint_where_the_decode_engine_said() -> None:
    with engine("prefill") as (led, workers, peer, _):
        assert led.pair(1, 7, "", PROMPT) == ""
        prefill_to_checkpoint(led)
        assert led.pairs[1].state == "ready" and led.radix.leases
        d = destination(7, peer.address)
        peer.tell(led, b"destination", d)
        [send] = workers.take()
        assert send.operation == "pd_send" and send.room == 7 and msgspec.json.decode(send.endpoint) == [ENDPOINT]
        assert send.items[KV] == led.radix.holdings[1].pages[:HANDOFF // PAGE] and send.dst_items == d.items
        assert send.items[GDN] == [led.radix.tree.match(PROMPT[:HANDOFF]).node.state]
        led.release(1, 0, PROMPT)  # the router asked for one token
        assert led.pairs and led.pending  # the checkpoint stays locked until the worker sent it
        workers.answer(send)
        led.poll()
        assert clean(led) and led.stats["sent"] == 1 and peer.nothing()


def test_a_destination_before_its_request_waits_for_it() -> None:
    with engine("prefill") as (led, workers, peer, _):
        peer.tell(led, b"destination", destination(7, peer.address))
        assert 7 in led.early
        led.pair(1, 7, "", PROMPT)
        prefill_to_checkpoint(led)
        [send] = workers.take()
        assert send.operation == "pd_send"
        workers.answer(send)
        led.poll()
        led.release(1, 0, PROMPT)
        assert clean(led) and not led.early


def test_a_prefill_request_that_ends_before_its_checkpoint_tells_the_decode_engine() -> None:
    with engine("prefill") as (led, workers, peer, _):
        led.pair(1, 7, "", PROMPT)
        peer.tell(led, b"destination", destination(7, peer.address))
        assert led.admit(1, PROMPT, len(PROMPT) + 8, step=0) is not None
        led.release(1, 0)  # aborted before it computed anything
        assert peer.nothing()  # its admission's step has not retired: it holds its items still
        led.retire(0)
        kind, s = peer.got(led)
        assert kind == b"status" and s.room == 7
        assert clean(led) and not workers.take()


def test_a_destination_for_a_request_that_ended_is_answered_at_once() -> None:
    with engine("prefill") as (led, _, peer, _):
        led.pair(1, 7, "", PROMPT)
        led.release(1, 0)
        peer.tell(led, b"destination", destination(7, peer.address))
        kind, s = peer.got(led)
        assert kind == b"status" and s.room == 7 and clean(led)


def test_with_steps_in_flight_a_prefill_request_ends_once_they_retired() -> None:
    """Overlap: the request is released while its last step is in flight; the checkpoint enters the tree
    when that step retires, and goes to the decode engine then."""
    with engine("prefill") as (led, workers, peer, _):
        led.pair(1, 7, "", PROMPT)
        peer.tell(led, b"destination", destination(7, peer.address))
        assert led.admit(1, PROMPT, len(PROMPT) + 8, step=0) is not None
        assert led.reserve(1, len(PROMPT), step=0) is not None
        led.release(1, 0, PROMPT)
        assert led.pairs[1].state == "new" and peer.nothing()
        led.retire(0)
        [send] = workers.take()
        assert send.operation == "pd_send"
        workers.answer(send)
        led.poll()
        assert clean(led)


def test_a_locked_checkpoint_no_destination_came_for_is_let_go() -> None:
    with engine("prefill") as (led, _, _, clock):
        led.pair(1, 7, "", PROMPT)
        prefill_to_checkpoint(led)
        led.release(1, 0, PROMPT)
        assert led.radix.leases and not led.pending  # a drain does not wait for it
        clock.now = TIMEOUT + 1
        led.poll()
        assert clean(led) and led.stats["gave_up"] == 1


@pytest.mark.parametrize("change", ["length", "ranks", "items"])
def test_a_destination_that_does_not_fit_fails_the_pair(change: str) -> None:
    with engine("prefill") as (led, workers, peer, _):
        led.pair(1, 7, "", PROMPT)
        prefill_to_checkpoint(led)
        d = destination(7, peer.address)
        bad: dict[str, Callable[[], Destination]] = {
            "length": lambda: destination(7, peer.address, length=128),
            "ranks": lambda: Destination(7, d.reply, [ENDPOINT, ENDPOINT], d.items, 0, HANDOFF),
            "items": lambda: Destination(7, d.reply, [ENDPOINT], {KV: d.items[KV][:-1], GDN: [9]}, 0, HANDOFF)}
        peer.tell(led, b"destination", bad[change]())
        kind, s = peer.got(led)
        assert kind == b"status" and s.room == 7 and not workers.take()
        led.release(1, 0, PROMPT)
        assert clean(led) and led.stats["failed"] == 1


def test_a_failed_send_tells_the_decode_engine() -> None:
    with engine("prefill") as (led, workers, peer, _):
        led.pair(1, 7, "", PROMPT)
        prefill_to_checkpoint(led)
        peer.tell(led, b"destination", destination(7, peer.address))
        [send] = workers.take()
        workers.answer(send, False, error="the decode worker no longer expects the pair")
        led.poll()
        kind, s = peer.got(led)
        assert kind == b"status" and "no longer expects" in s.error
        led.release(1, 0, PROMPT)
        assert clean(led)
