"""Prefill/decode disaggregation on the scheduler host (doc/specs/2026-11-27-pd-disaggregation.md), after
SGLang's ``disaggregation/``: a router sends each request to a prefill engine and a decode engine with the
same ``bootstrap_room``; the decode engine reserves items for the prompt's checkpoint and tells the prefill
engine where they are (``Destination``, on the prefill engine's bootstrap socket); the workers hand the
checkpoint over into them (the decode worker reads it, or is sent a copy), and the decode engine admits
the request from there.

``DisaggLedger`` wraps the GPU ledger of the single scheduling domain (``RadixLedger``, or the hierarchical
cache over it); ``ledger@1`` is the inner ledger's, plus:

- **Decode.** A paired request waits (``defer``) while its handoff checkpoint, the prompt up to ``length``
  (the last point of the checkpoint grid it may start from, ``_handoff``), comes: pages beyond what the
  GPU cache holds and a slot are leased from the radix ledger, the worker is told to expect them
  (``pd_expect``) and the prefill engine where they are. Once the worker has them, the checkpoint
  enters the tree (``graft``) and the request is admitted as any prefix hit: it computes the rest of its
  prompt and samples. A transfer that fails, or does not come within ``pd.timeout_s``, stops holding the
  request, which computes its prompt itself; its items go back only once the worker answered (after a
  ``pd_cancel``), never on time alone.
- **Prefill.** A paired request keeps its state at ``length`` (``RadixLedger.mark``); when that checkpoint
  enters the tree its node is locked, and once the decode engine's ``Destination`` is there too, the
  worker hands it over (``pd_send``). The request itself ends as usual (the router asks for one token);
  the lock outlives it until the worker answers, or ``pd.timeout_s`` passed without a destination.
  A destination may come before its request: it waits for it as long.

Short prompts (``length`` 0) are computed by both engines alone. Nothing here waits: the bootstrap socket
is read without blocking and written without blocking (a message that cannot be queued is dropped, and
the other side's timeout takes over).
"""

from __future__ import annotations

import os
import socket
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import msgspec
import zmq

from core.contracts.ledger import Admitted, Reserved

from .cache_client import CacheClient, Call
from .hierarchy import HierarchicalLedger
from .radix import KV, Lease, RadixLedger

type Mode = Literal["prefill", "decode"]
MODES = ("prefill", "decode")
STATS_EVERY_S = 60.0


class Destination(msgspec.Struct, frozen=True):
    """Decode scheduler -> prefill scheduler: where and into which items the checkpoint goes."""

    room: int
    reply: str
    """The decode engine's bootstrap socket, for ``Status``."""
    endpoints: list[str]
    """The decode workers' ``pd_endpoint``, by rank."""
    items: dict[str, list[int]]
    kv_offset: int
    """Pages the decode engine holds already: ``items`` start there."""
    length: int
    """The handoff length; the prefill engine's must be the same."""


class Status(msgspec.Struct, frozen=True):
    """Prefill scheduler -> decode scheduler: the checkpoint will not come."""

    room: int
    error: str


@dataclass
class Pair:
    request: int
    room: int
    bootstrap: str
    prompt: Sequence[int]
    length: int
    since: float
    state: str = "new"
    """Decode: ``new``, ``waiting`` (expected, destination sent), ``cancelling``, ``done``. Prefill:
    ``new``, ``ready`` (checkpoint locked), ``sending``, ``done``."""
    lease: Lease | None = None
    destination: Destination | None = None
    call: int | None = None
    """The ``pd_expect`` or ``pd_send`` in flight."""
    ended: bool = False
    """The request is gone; the pair stays while its lease does."""


def _note(text: str) -> None:
    print(f"core.state.alloc: pd: {text}", file=sys.stderr, flush=True)


class DisaggLedger:
    caches = True

    def __init__(self, inner: RadixLedger | HierarchicalLedger, radix: RadixLedger, client: CacheClient, *,
                 mode: Mode, bootstrap_port: int, bootstrap_bind: str, bootstrap_host: str,
                 timeout_s: float = 30.0, clock: Callable[[], float] = time.monotonic) -> None:
        if mode not in MODES:
            raise ValueError(f"pd.mode = {mode!r}: one of {list(MODES)}")
        if bootstrap_port <= 0:
            raise ValueError("a prefill or decode engine needs pd.bootstrap_port")
        self.inner, self.radix, self.client = inner, radix, client
        self.mode, self.timeout_s, self.clock = mode, timeout_s, clock
        self.pairs: dict[int, Pair] = {}
        self.rooms: dict[int, int] = {}
        """room -> request."""
        self.early: dict[int, tuple[Destination, float]] = {}
        """Prefill: destinations of rooms whose request has not come yet."""
        self.failed: dict[int, tuple[str, float]] = {}
        """Prefill: rooms whose request ended before it could send, for a destination still to come."""
        self.calls: dict[int, Pair | None] = {}
        """Calls of this ledger on the shared client (``pd_endpoint`` and ``pd_cancel`` have no pair)."""
        self.endpoints: list[str] = []
        """Decode: the workers' ``pd_endpoint``, by rank."""
        self.endpoint_call: int | None = None
        self.endpoint_after = 0.0
        """Asked again from then on, after an answer without one."""
        self.zctx: zmq.Context[zmq.Socket[bytes]] = zmq.Context()
        self.pull = self.zctx.socket(zmq.PULL)
        self.pull.setsockopt(zmq.LINGER, 0)
        self.pull.bind(f"tcp://{bootstrap_bind}:{bootstrap_port}")
        self.address = f"{resolve_host(bootstrap_host)}:{bootstrap_port}"
        """Where the other engine reaches this one."""
        self.push: dict[str, zmq.Socket[bytes]] = {}
        self.stats = {"paired": 0, "sent": 0, "received": 0, "failed": 0, "gave_up": 0, "local": 0}
        self.reported: dict[str, int] = dict(self.stats)
        self.reported_at = -STATS_EVERY_S
        if mode == "decode":
            self._ask_endpoint()

    def close(self) -> None:
        self._report(final=True)
        for s in [self.pull, *self.push.values()]:
            s.close(linger=0)
        self.zctx.term()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)  # the GPU cache's own state, for whoever looks into it

    # ---------------------------------------------------------------- ledger@1: the inner ledger's

    @property
    def ready(self) -> bool:
        return self.inner.ready

    @property
    def align(self) -> int:
        return self.inner.align

    @property
    def max_requests(self) -> int | None:
        return self.inner.max_requests

    def prefill_end(self, start: int, end: int, prompt_len: int) -> int:
        return self.inner.prefill_end(start, end, prompt_len)

    def set_capacity(self, items: Mapping[str, int]) -> None:
        self.inner.set_capacity(items)

    def flush(self) -> None:
        self.inner.flush()

    def fits(self, tokens: int) -> bool:
        return self.inner.fits(tokens)

    def match(self, request: int, prompt: Sequence[int]) -> int:
        return self.inner.match(request, prompt)

    def reserve(self, request: int, upto: int, step: int, speculative: bool = False) -> Reserved | None:
        return self.inner.reserve(request, upto, step, speculative)

    def items(self, request: int) -> dict[str, list[int]]:
        return self.inner.items(request)

    def cancel(self, request: int, step: int) -> None:
        self.inner.cancel(request, step)

    def restart(self, request: int) -> bool:
        return self.inner.restart(request)

    def check(self) -> list[str]:
        return self.inner.check()

    def admit(self, request: int, prompt: Sequence[int], tokens: int, step: int) -> Admitted | None:
        got = self.inner.admit(request, prompt, tokens, step)
        p = self.pairs.get(request)
        if got is not None and p is not None and self.mode == "prefill" and p.state == "new":
            if got.prefix < p.length:
                self.radix.mark(request, p.length)
            else:  # the GPU cache has the checkpoint: it can go at once
                self._look(p)
        return got

    # A checkpoint enters the tree when a request commits a chunk, or ends (maybe only once the steps in
    # flight retired): the prefill side looks for its pairs' after each.

    def commit(self, request: int, prompt: Sequence[int]) -> None:
        self.inner.commit(request, prompt)
        if (p := self.pairs.get(request)) is not None:
            self._look(p)

    def release(self, request: int, last_step: int, tokens: Sequence[int] = ()) -> None:
        self.inner.release(request, last_step, tokens)
        if (p := self.pairs.get(request)) is not None:
            p.ended = True
            self._look(p)
            self._settle(p, "the request ended")

    def retire(self, step: int, ran: bool = True, advanced: Mapping[int, int] | None = None) -> None:
        self.inner.retire(step, ran, advanced)
        for p in [p for p in self.pairs.values() if p.ended and p.state == "new"]:
            self._look(p)
            self._settle(p, "the request ended before its checkpoint was computed")

    # ---------------------------------------------------------------- the pairs

    @property
    def pending(self) -> bool:
        """Transfers a worker may still be making: a drain waits for them. A checkpoint locked for a
        destination that has not come is not one; if the change rebuilds this ledger, the decode engine
        times out and computes the prompt itself."""
        return self.inner.pending or any(p.call is not None for p in self.pairs.values())

    def pair(self, request: int, room: int, bootstrap: str, prompt: Sequence[int]) -> str:
        if request in self.pairs:
            return f"request {request} is paired already"
        if room in self.rooms:
            return f"bootstrap_room {room} is in use"
        if self.mode == "decode" and not bootstrap:
            return "a decode request needs the prefill engine's bootstrap host:port"
        p = Pair(request, room, bootstrap, prompt, self._handoff(prompt), self.clock())
        self.pairs[request], self.rooms[room] = p, request
        self.stats["paired"] += 1
        if not p.length:  # too short for a checkpoint: both engines compute it
            p.state = "done"
            self.stats["local"] += 1
        if self.mode == "prefill" and room in self.early:
            p.destination = self.early.pop(room)[0]
        return ""

    def defer(self, request: int, prompt: Sequence[int]) -> bool:
        p = self.pairs.get(request)
        if p is not None and self.mode == "decode" and self._waits(p, prompt):
            return True
        return self.inner.defer(request, prompt)

    def poll(self) -> bool:
        changed = self._receive()
        done = self.client.poll()
        mine = [c for c in done if c.request_id in self.calls]
        theirs = [c for c in done if c.request_id not in self.calls]
        for call in mine:
            self._answered(call)
        if isinstance(self.inner, HierarchicalLedger):
            changed = self.inner.poll(theirs) or changed
        now = self.clock()
        for p in list(self.pairs.values()):
            self._timeouts(p, now)
        for room, (d, at) in list(self.early.items()):
            if now - at > self.timeout_s:
                del self.early[room]
                self._push(d.reply, b"status", Status(room, "the prefill engine never got the request"))
        for room, (_, at) in list(self.failed.items()):
            if now - at > self.timeout_s:
                del self.failed[room]
        if self.mode == "decode" and not self.endpoints and self.endpoint_call is None and now >= self.endpoint_after:
            self._ask_endpoint()
        self._report()
        return changed or bool(mine)

    def _report(self, final: bool = False) -> None:
        """A line of counts at most every ``STATS_EVERY_S``, when they changed; and at the end."""
        now = self.clock()
        if not final and (now < self.reported_at + STATS_EVERY_S or self.stats == self.reported):
            return
        self.reported_at, self.reported = now, dict(self.stats)
        _note(f"{self.mode}: " + ", ".join(f"{k} {v}" for k, v in self.stats.items()))

    # ---------------------------------------------------------------- decode

    def _waits(self, p: Pair, prompt: Sequence[int]) -> bool:
        if p.state == "waiting":
            return True
        if p.state != "new":
            return False
        if self.radix.match(p.request, prompt) >= p.length:
            p.state = "done"  # the GPU cache has it
            self.stats["local"] += 1
            return False
        if not self.endpoints or not self.radix.ready or self.radix.stale:
            return True  # until the timeout: the workers have not said where they take checkpoints yet
        anchor = self.radix._resolve_match(p.request, prompt).node
        first = anchor.depth // self.radix.page
        lease = self.radix.lease(anchor, p.length // self.radix.page - first, slot=True)
        if lease is None or lease.slot is None:
            p.state = "done"  # no room for it now: it computes its prompt
            self.stats["local"] += 1
            return False
        items = {KV: list(lease.pages), self.radix.slot_kind: [lease.slot]}
        p.lease, p.state = lease, "waiting"
        p.call = self._call(p, "pd_expect", room=p.room, items=items, kv_offset=first,
                            endpoint=msgspec.json.encode(self.endpoints).decode())
        self._push(p.bootstrap, b"destination", Destination(p.room, self.address, self.endpoints, items, first,
                                                            p.length))
        return True

    def _cancel(self, p: Pair, why: str) -> None:
        """Stop waiting: the request computes its prompt; the lease goes once the worker answered."""
        if p.state != "waiting":
            return
        p.state = "cancelling"
        self.stats["gave_up"] += 1
        _note(f"room {p.room}: {why}; the request computes its prompt")
        self._call(None, "pd_cancel", room=p.room)

    def _expected(self, p: Pair, ok: bool, error: str) -> None:
        lease, p.lease = p.lease, None
        if lease is not None:
            if ok:  # also after a cancel: it is the prompt's checkpoint, for whoever asks for it next
                self.radix.graft(lease, p.prompt[:p.length])
                self.stats["received"] += 1
            else:
                self.radix.end_lease(lease)
                if p.state == "waiting":
                    self.stats["failed"] += 1
                    self.endpoints = []  # asked again: the workers' stores may have moved
                    _note(f"room {p.room}: {error or 'the checkpoint did not come'}; the request computes its prompt")
        p.state = "done"
        self._settle(p, "")

    # ---------------------------------------------------------------- prefill

    def _look(self, p: Pair) -> None:
        """Lock the pair's checkpoint once it is in the tree, whoever computed it."""
        if self.mode != "prefill" or p.state != "new":
            return
        m = self.radix.tree.match(p.prompt[:p.length])
        if m.node.depth == p.length and m.node.state is not None:
            p.lease, p.state = self.radix.lease(m.node), "ready"
            self._send(p)

    def _send(self, p: Pair) -> None:
        d, lease = p.destination, p.lease
        if p.state != "ready" or d is None or lease is None:
            return
        pages = self.radix.tree.pages_to(lease.node)
        why = ""
        if d.length != p.length:
            why = f"the decode engine hands off at {d.length}, this one at {p.length} (another page size or grid?)"
        elif len(d.endpoints) != len(self.client.ranks):
            why = f"the decode engine has {len(d.endpoints)} worker(s), this one {len(self.client.ranks)}"
        elif d.kv_offset > len(pages) or len(d.items.get(KV, [])) != len(pages) - d.kv_offset \
                or len(d.items.get(self.radix.slot_kind, [])) != 1 or lease.node.state is None:
            why = "the decode engine's items do not fit the checkpoint"
        if why:
            self._fail(p, why)
            return
        assert lease.node.state is not None
        p.state = "sending"
        p.call = self._call(p, "pd_send", room=p.room, endpoint=msgspec.json.encode(d.endpoints).decode(),
                            kv_offset=d.kv_offset,
                            items={KV: pages[d.kv_offset:], self.radix.slot_kind: [lease.node.state]},
                            dst_items=d.items)

    def _sent(self, p: Pair, ok: bool, error: str) -> None:
        if ok:
            self.stats["sent"] += 1
            self._drop_lease(p)
            p.state = "done"
            self._settle(p, "")
        else:
            self._fail(p, error or "the worker could not send the checkpoint")

    def _fail(self, p: Pair, why: str) -> None:
        self.stats["failed"] += 1
        _note(f"room {p.room}: {why}")
        if p.destination is not None:
            self._push(p.destination.reply, b"status", Status(p.room, why))
        self._drop_lease(p)
        p.state = "done"
        self._settle(p, "")

    # ---------------------------------------------------------------- both

    def _settle(self, p: Pair, why: str) -> None:
        """Forget a pair once its request is gone and nothing of it is in flight."""
        if not p.ended:
            return
        if self.mode == "decode" and p.state == "waiting":
            self._cancel(p, why or "the request ended")
            return
        if self.mode == "decode" and p.state == "new":
            p.state = "done"
        if self.mode == "prefill" and p.state == "new":
            if p.request in self.radix.holdings:
                return  # it ends once the steps in flight retired: the checkpoint may still come
            if p.destination is not None:
                self._push(p.destination.reply, b"status", Status(p.room, why or "the request ended"))
            else:
                self.failed[p.room] = (why or "the request ended", self.clock())
            p.state = "done"
        if p.state == "done" and p.lease is None and p.call is None:
            self.pairs.pop(p.request, None)
            self.rooms.pop(p.room, None)

    def _timeouts(self, p: Pair, now: float) -> None:
        if now - p.since <= self.timeout_s:
            return
        if self.mode == "decode":
            if p.state == "new":
                p.state = "done"
                self.stats["local"] += 1
                self._settle(p, "")
            else:
                self._cancel(p, f"no checkpoint in {self.timeout_s} s")
        elif p.state == "ready":  # locked, and no destination came
            self.stats["gave_up"] += 1
            self._drop_lease(p)
            p.state = "done"
            self._settle(p, "")
        elif p.state == "new" and p.destination is not None:  # it never reached its checkpoint
            self._fail(p, f"no checkpoint in {self.timeout_s} s")

    def _answered(self, call: Call) -> None:
        p = self.calls.pop(call.request_id)
        error = next((a.error for a in call.answers.values() if a is not None and a.error), "")
        if p is None:
            if call.request_id == self.endpoint_call:
                self.endpoint_call = None
                got = [call.answers.get(r) for r in self.client.ranks]
                if all(a is not None and a.endpoint for a in got):
                    self.endpoints = [a.endpoint for a in got if a is not None]
                else:
                    self.endpoint_after = self.clock() + 1.0
                    _note(f"the workers have no endpoint yet ({error or 'not attached'}); asking again in 1 s")
            return
        p.call = None
        if call.operation == "pd_expect":
            self._expected(p, call.ok, error)
        elif call.operation == "pd_send":
            self._sent(p, call.ok, error)

    def _call(self, p: Pair | None, operation: Any, **fields: Any) -> int:
        call = self.client.call(operation, **fields)
        self.calls[call] = p
        return call

    def _ask_endpoint(self) -> None:
        self.endpoint_call = self._call(None, "pd_endpoint")

    def _drop_lease(self, p: Pair) -> None:
        if p.lease is not None:
            self.radix.end_lease(p.lease)
            p.lease = None

    # ---------------------------------------------------------------- bootstrap

    def _receive(self) -> bool:
        got = False
        for _ in range(256):
            try:
                kind, raw = self.pull.recv_multipart(zmq.NOBLOCK)[:2]
            except zmq.Again:
                break
            except ValueError:
                continue
            got = True
            try:
                if kind == b"destination":
                    self._destination(msgspec.msgpack.decode(raw, type=Destination))
                elif kind == b"status":
                    self._status(msgspec.msgpack.decode(raw, type=Status))
            except msgspec.DecodeError as e:
                _note(f"bootstrap message dropped: {e}")
        return got

    def _destination(self, d: Destination) -> None:
        if self.mode != "prefill":
            return
        if d.room in self.failed:
            self._push(d.reply, b"status", Status(d.room, self.failed.pop(d.room)[0]))
            return
        rid = self.rooms.get(d.room)
        if rid is None:
            self.early[d.room] = (d, self.clock())  # its request is on its way
            return
        p = self.pairs[rid]
        if p.destination is None:
            p.destination = d
            self._send(p)

    def _status(self, s: Status) -> None:
        rid = self.rooms.get(s.room)
        if rid is not None and self.mode == "decode":
            self._cancel(self.pairs[rid], f"the prefill engine: {s.error}")

    def _push(self, address: str, kind: bytes, payload: Destination | Status) -> None:
        target = address if "://" in address else f"tcp://{address}"
        s = self.push.get(target)
        if s is None:
            s = self.push[target] = self.zctx.socket(zmq.PUSH)
            s.setsockopt(zmq.LINGER, 0)
            s.connect(target)
        try:
            s.send_multipart([kind, msgspec.msgpack.encode(payload)], zmq.NOBLOCK)
        except zmq.Again:
            _note(f"{target} takes no bootstrap message now; dropped (its timeout takes over)")

    # ---------------------------------------------------------------- helpers

    def _handoff(self, prompt: Sequence[int]) -> int:
        """The last point of the checkpoint grid a decode engine may start the prompt from: it computes
        ``alloc.prefix_replay_tokens`` at least (``RadixLedger._limit``)."""
        return len(self.radix._limit(prompt)) // self.radix.grid * self.radix.grid


def resolve_host(configured: str) -> str:
    """Where the other engine reaches this host: ``configured``, else ``POD_IP``, ``HOST_IP``, else this
    host's name resolved (as the workers' ``state.host_cache``)."""
    if configured:
        return configured
    for name in ("POD_IP", "HOST_IP"):
        if os.environ.get(name):
            return os.environ[name]
    return socket.gethostbyname(socket.gethostname())
