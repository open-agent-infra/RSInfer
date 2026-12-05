"""Prefill/decode transfers between the workers of two engines (doc/specs/2026-11-27-pd-disaggregation.md).

A decode worker expects a checkpoint for free items its ledger leased (``pd_expect``) and tells where to
reach it (``pd_endpoint``); a prefill worker hands its checkpoint's items over (``pd_send``), into the items
the decode side preallocated, as SGLang's ``KVReceiver`` preallocates (``disaggregation/``). Two backends:

- ``mooncake``: the decode worker reads the prefill worker's device memory into its own items with
  Mooncake's Transfer Engine, one-sided (RDMA, GPU-direct where the NICs allow; or TCP). The prefill
  worker ``offer``s the checkpoint (its Transfer Engine session, every segment's base address, the source
  items) and keeps it, its scheduler holding the items, until the decode worker says ``done`` (or
  ``refuse``), or ``pd.abort_timeout_s`` passed. The decode worker starts a read only within a quarter of
  that after it took the offer, and uses it only if it ended within half: so it never uses pages the
  prefill side may have let go. Neither side ever writes the other's memory.
- ``stream``: the prefill worker copies the items into one host buffer (pinned on a GPU), every segment
  at an offset both sides compute from the layout, and sends it as one ZMQ frame without copying it
  again; the decode worker copies the frame into a host buffer of its own and from there into its items.
  Works everywhere, the CPU included.

The decode worker answers ``pd_expect`` only once its items hold the checkpoint, or once nothing writes
them any more (its own read or copy ended); its scheduler gives the items back only then. What comes for a
pair before its ``pd_expect`` (the prefill side heard of the pair from the decode scheduler, which told its
own worker at the same time) waits for it, ``pd.abort_timeout_s`` at most. Both sides check that the other
runs the same weights (``weights.version``) and keeps its states in the same layout: a checkpoint of other
weights is never handed over.

The worker loop's thread only queues device copies, sends and receives without copying, and looks at
what finished: what takes time in proportion to a checkpoint (allocating a host buffer, copying a received
frame into one, the Transfer Engine's reads) runs on an I/O thread, so the steps of the other requests go
on meanwhile. A pair whose handling fails is answered as not done; the others go on.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import importlib
import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

import msgspec
import numpy as np
import torch
import zmq

from core.contracts.cache import Command

from .copies import Copy, Job, Staging
from .direct_pool import runs
from .layout import ALIGN, Layout, Segment
from .mooncake_store import resolve_hostname

type Placed = list[tuple[Segment, int, int]]
"""Where a checkpoint's segments are in its host buffer: (segment, rows, byte offset)."""

BACKENDS = ("stream", "mooncake")
SEND_QUEUE = 16
"""Messages queued for one peer at most: a ``stream`` checkpoint stays queued in its host buffer, so a peer
that went away holds this many of them here at most; past that, sends fail and the other side falls back."""


class Attached(Protocol):
    @property
    def pages(self) -> Layout: ...
    @property
    def slots(self) -> Layout: ...
    @property
    def page_views(self) -> list[torch.Tensor]: ...
    @property
    def slot_views(self) -> list[torch.Tensor]: ...
    @property
    def copies(self) -> Any: ...


@dataclass(frozen=True)
class PdSettings:
    backend: str = "stream"
    bind: str = "*"
    host: str = ""
    port: int = 0
    protocol: str = "tcp"
    device: str = ""
    abort_timeout_s: float = 30.0


class Endpoint(msgspec.Struct, frozen=True):
    """Where and how a decode worker takes a checkpoint; opaque to the schedulers."""

    address: str
    backend: str
    pages: str
    slots: str
    """The two layouts' fingerprints: a prefill worker of another layout does not send."""
    weights: str
    """``weights.version``: a prefill worker of other weights does not send."""


class Data(msgspec.Struct, frozen=True):
    """``stream``: the header of a checkpoint's bytes."""

    room: int
    pages: int
    kv: str
    slot: str
    weights: str


class Offer(msgspec.Struct, frozen=True):
    """``mooncake``: a checkpoint the decode worker may read, until it says ``done`` or ``refuse``."""

    room: int
    reply: str
    weights: str
    session: str
    """The prefill worker's Transfer Engine."""
    page_ptrs: list[int]
    slot_ptrs: list[int]
    """Each segment's buffer (row 0, the padding item, first)."""
    pages: list[int]
    slot: int


class Signal(msgspec.Struct, frozen=True):
    room: int
    reply: str = ""
    ok: bool = True


@dataclass
class Expect:
    command: Command
    pages: list[int]
    slot: int
    state: str = "waiting"
    """``waiting``; ``read`` while it reads the offered checkpoint (``mooncake``); ``stage`` while the data
    that came is copied into a host buffer, ``copy`` while it is copied into the items (``stream``)."""
    cancelled_at: float | None = None
    """A cancel came while the items were being written: they go back once that ended."""
    copy: Copy | None = None
    io: Future[Any] | None = None
    placed: Placed = field(default_factory=list[tuple[Segment, int, int]])
    buffer: torch.Tensor | None = None
    offer: Offer | None = None
    taken_at: float = 0.0
    """When the offer was taken off the socket: the read is used only if it ended soon enough after."""


@dataclass
class Send:
    command: Command
    endpoint: Endpoint
    since: float
    copy: Copy | None = None
    io: Future[Any] | None = None
    """``stream``: the host buffer being allocated."""
    placed: Placed = field(default_factory=list[tuple[Segment, int, int]])
    buffer: torch.Tensor | None = None
    state: str = "alloc"
    """``stream``: ``alloc``, ``copy``; ``mooncake``: ``offered``, then ``done`` or ``refuse``."""
    ok: bool = False
    weights: str = ""


@dataclass
class Answer:
    command: Command
    ok: bool
    error: str = ""


def _note(text: str) -> None:
    print(f"state.host_cache: pd: {text}", file=sys.stderr, flush=True)


class PdTransport:
    def __init__(self, settings: PdSettings, rank: int, *, clock: Callable[[], float] = time.monotonic) -> None:
        if settings.backend not in BACKENDS:
            raise ValueError(f"pd.transfer_backend = {settings.backend!r}: one of {list(BACKENDS)}")
        if settings.port <= 0:
            raise ValueError("a prefill or decode engine needs pd.transfer_port")
        if settings.protocol not in ("tcp", "rdma"):
            raise ValueError(f"pd.transfer_protocol = {settings.protocol!r}: tcp or rdma")
        self.settings, self.clock, self.rank = settings, clock, rank
        port = settings.port + rank
        self.zctx: zmq.Context[zmq.Socket[bytes]] = zmq.Context()
        self.pull = self.zctx.socket(zmq.PULL)
        self.pull.bind(f"tcp://{settings.bind}:{port}")
        self.address = f"tcp://{resolve_hostname(settings.host)}:{port}"
        self.push: dict[str, zmq.Socket[bytes]] = {}
        self.expects: dict[int, Expect] = {}
        self.early: dict[int, tuple[list[zmq.Frame], float]] = {}
        """Decode: what came for pairs not expected yet; the prefill side may be ahead of this worker's
        own scheduler's ``pd_expect``."""
        self.gone: dict[int, float] = {}
        """Decode: pairs answered lately: what still comes for them is refused or dropped."""
        self.sends: dict[int, Send] = {}
        self.flying: list[tuple[zmq.MessageTracker, torch.Tensor]] = []
        """Prefill, ``stream``: host buffers sent without a copy, kept until ZMQ let go of them."""
        self.io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pd-transfer")
        self.engine: Any = None
        self.session = ""
        self.registered: list[int] = []
        self.stats = {"sent": 0, "received": 0, "refused": 0}

    # ------------------------------------------------------------------ stores

    def attach(self, at: Attached) -> None:
        if self.settings.backend != "mooncake":
            return
        if self.engine is None:
            if self.settings.protocol == "tcp":
                # Mooncake picks any RDMA device it finds otherwise, also for tcp.
                os.environ.setdefault("MC_FORCE_TCP", "1")
            try:
                module = importlib.import_module("mooncake.engine")  # an optional dependency
            except ImportError as e:
                raise RuntimeError("pd.transfer_backend = mooncake needs Mooncake's Transfer Engine (the "
                                   "mooncake-transfer-engine package), or pd.transfer_backend = stream") from e
            engine: Any = module.TransferEngine()
            host = resolve_hostname(self.settings.host)
            code = engine.initialize(host, "P2PHANDSHAKE", self.settings.protocol, self.settings.device)
            if code:
                raise RuntimeError(f"Mooncake TransferEngine.initialize returned {code}")
            self.engine, self.session = engine, f"{host}:{engine.get_rpc_port()}"
        views = [*at.page_views, *at.slot_views]
        buffers = {v.untyped_storage().data_ptr(): v.untyped_storage().nbytes() for v in views}
        if self.engine.batch_register_memory(list(buffers), list(buffers.values())):
            raise RuntimeError("Mooncake TransferEngine could not register the state stores")
        self.registered = list(buffers)

    def detach(self) -> None:
        # reads and copies in flight write the stores; host buffers being made do not, but are waited for too
        concurrent.futures.wait([x.io for x in [*self.expects.values(), *self.sends.values()] if x.io is not None])
        if self.engine is not None and self.registered:
            self.engine.batch_unregister_memory(self.registered)
        self.registered = []

    def endpoint(self, at: Attached, weights: str) -> str:
        return msgspec.json.encode(Endpoint(self.address, self.settings.backend, at.pages.fingerprint,
                                            at.slots.fingerprint, weights)).decode()

    def close(self) -> None:
        self.io.shutdown(wait=True)
        self.detach()
        for s in [self.pull, *self.push.values()]:
            s.close(linger=0)
        self.zctx.term()

    # ------------------------------------------------------------------ decode side

    def expect(self, command: Command, at: Attached, weights: str) -> list[Answer]:
        pages = command.items.get(at.pages.kind, [])
        slots = command.items.get(at.slots.kind, [])
        if len(slots) != 1:
            return [Answer(command, False, "pd_expect needs one slot")]
        try:
            told = msgspec.json.decode(command.endpoint, type=list[str])
        except msgspec.DecodeError:
            told = []
        if len(told) <= self.rank or told[self.rank] != self.endpoint(at, weights):
            self.gone[command.room] = self.clock()
            return [Answer(command, False, "the prefill engine was told an endpoint this worker no longer has")]
        self.expects[command.room] = Expect(command, list(pages), slots[0])
        early = self.early.pop(command.room, None)
        return self._take(early[0], at, weights, early[1]) if early is not None else []

    def cancel(self, command: Command) -> list[Answer]:
        """The decode scheduler stops waiting: answers for the expect and the cancel, now or once the
        read or copy into its items ended."""
        e = self.expects.get(command.room)
        if e is None:
            return [Answer(command, True)]
        if e.state in ("read", "stage", "copy"):
            e.cancelled_at = self.clock()
            return [Answer(command, True)]
        self._end(command.room)
        return [Answer(e.command, False, "cancelled"), Answer(command, True)]

    def _end(self, room: int) -> Expect:
        self.gone[room] = self.clock()
        return self.expects.pop(room)

    # ------------------------------------------------------------------ prefill side

    def send(self, command: Command, at: Attached, weights: str) -> Answer | None:
        try:
            endpoints = msgspec.json.decode(command.endpoint, type=list[str])
            if self.rank >= len(endpoints):
                return Answer(command, False, f"the decode engine has {len(endpoints)} worker(s), this is rank {self.rank}")
            endpoint = msgspec.json.decode(endpoints[self.rank], type=Endpoint)
        except msgspec.DecodeError as e:
            return Answer(command, False, f"bad endpoint: {e}")
        if endpoint.weights != weights:
            return Answer(command, False, f"the decode worker runs other weights ({endpoint.weights!r}, this one "
                                          f"{weights!r})")
        if (endpoint.pages, endpoint.slots) != (at.pages.fingerprint, at.slots.fingerprint):
            return Answer(command, False, "the decode worker keeps its states in another layout")
        if endpoint.backend != self.settings.backend:
            return Answer(command, False, f"the decode worker takes {endpoint.backend}, this one sends "
                                          f"{self.settings.backend}")
        pages = command.items.get(at.pages.kind, [])
        dst = command.dst_items.get(at.pages.kind, [])
        if len(pages) != len(dst) or len(command.items.get(at.slots.kind, [])) != 1 \
                or len(command.dst_items.get(at.slots.kind, [])) != 1:
            return Answer(command, False, "source and destination items do not pair up")
        s = Send(command, endpoint, self.clock(), weights=weights)
        if self.settings.backend == "stream":
            s.placed, size = _place(at, len(pages))
            s.io = self.io.submit(_host_buffer, size, at.page_views[0].is_cuda)
        else:
            s.state = "offered"
            self._push(endpoint.address, b"offer", Offer(
                command.room, self.address, weights, self.session, [v.data_ptr() for v in at.page_views],
                [v.data_ptr() for v in at.slot_views], list(pages), command.items[at.slots.kind][0]))
        self.sends[command.room] = s
        return None

    # ------------------------------------------------------------------ progress

    def poll(self, at: Attached | None, weights: str) -> list[Answer]:
        out: list[Answer] = []
        for _ in range(64):
            try:
                frames = self.pull.recv_multipart(zmq.NOBLOCK, copy=False)
            except zmq.Again:
                break
            try:
                out += self._take(frames, at, weights, self.clock())
            except Exception as error:  # noqa: BLE001 - this message is dropped, the others go on
                _note(f"message dropped: {type(error).__name__}: {error}")
        if self.flying:
            self.flying = [(t, b) for t, b in self.flying if not t.done]
        now = self.clock()
        for room, e in list(self.expects.items()):
            try:
                out += self._progress(room, e, at, now)
            except Exception as error:  # noqa: BLE001 - this pair fails, the others go on
                _note(f"pair {room}: {type(error).__name__}: {error}")
                writing = (e.io is not None and not e.io.done()) or (e.copy is not None and not e.copy.ready())
                if not writing and room in self.expects:  # nothing writes its items any more
                    self._end(room)
                    out.append(Answer(e.command, False, f"{type(error).__name__}: {error}"))
        limit = self.settings.abort_timeout_s
        if self.early:
            self.early = {r: v for r, v in self.early.items() if now - v[1] <= limit}
        if self.gone:
            self.gone = {r: t for r, t in self.gone.items() if now - t <= limit}
        for room, s in list(self.sends.items()):
            try:
                answer = self._advance(room, s, at)
            except Exception as error:  # noqa: BLE001 - this pair fails, the others go on
                _note(f"pair {room}: {type(error).__name__}: {error}")
                answer = Answer(s.command, False, f"{type(error).__name__}: {error}")
            if answer is not None:
                del self.sends[room]
                out.append(answer)
        return out

    def _progress(self, room: int, e: Expect, at: Attached | None, now: float) -> list[Answer]:
        if e.state == "stage" and e.io is not None and e.io.done():
            return self._staged(room, e, at)
        if e.state == "read" and e.io is not None and e.io.done():
            return self._read_ended(room, e, now)
        if e.copy is not None and e.copy.ready():
            self._end(room)
            self.stats["received"] += 1
            return [Answer(e.command, True)]
        return []

    def _take(self, frames: Sequence[zmq.Frame], at: Attached | None, weights: str, taken: float) -> list[Answer]:
        """One message; ``taken``: when it was taken off the socket."""
        kind = frames[0].bytes
        try:
            if len(frames) < 2:
                raise msgspec.DecodeError("no header")
            head = frames[1].bytes
            data = msgspec.msgpack.decode(head, type=Data) if kind == b"data" else None
            offer = msgspec.msgpack.decode(head, type=Offer) if kind == b"offer" else None
            first = data or offer
            signal = msgspec.msgpack.decode(head, type=Signal) if first is None else Signal(first.room)
        except msgspec.DecodeError as e:
            _note(f"message dropped: {e}")
            return []
        room = signal.room
        e = self.expects.get(room)
        s = self.sends.get(room)
        if kind in (b"data", b"offer") and e is None:
            if room not in self.gone:
                self.early[room] = (list(frames), taken)
            elif offer is not None:  # given up here: the prefill side need not keep it
                self._push(offer.reply, b"refuse", Signal(room, self.address))
            return []
        if data is not None:
            return self._data(data, frames[2:], at, weights)
        if offer is not None:
            return self._offered(offer, at, weights, taken)
        if kind in (b"done", b"refuse") and s is not None and s.state == "offered":
            s.state, s.ok = kind.decode(), kind == b"done" and signal.ok
        return []

    def _offered(self, offer: Offer, at: Attached | None, weights: str, taken: float) -> list[Answer]:
        e = self.expects[offer.room]
        if e.state != "waiting":
            return []  # the same offer again: the read of the first goes on
        why = ""
        if at is None:
            why = "the stores were detached"
        elif offer.weights != weights:
            why = f"the prefill worker runs other weights ({offer.weights!r}, this one {weights!r})"
        elif len(offer.pages) != len(e.pages) or len(offer.page_ptrs) != len(at.page_views) \
                or len(offer.slot_ptrs) != len(at.slot_views):
            why = "the checkpoint does not fit the expected items"
        elif self.clock() - taken > self.settings.abort_timeout_s / 4:
            why = "the offer came too long ago: the prefill worker may let its pages go before a read would end"
        if why:
            self._end(offer.room)
            self._push(offer.reply, b"refuse", Signal(offer.room, self.address))
            return [Answer(e.command, False, why)]
        assert at is not None
        e.offer, e.taken_at, e.state = offer, taken, "read"
        e.io = self.io.submit(self._read, e, offer, at)
        return []

    def _read(self, e: Expect, offer: Offer, at: Attached) -> int:
        """Every segment's rows of the offered items into this worker's, by runs adjacent on both sides."""
        mine_at: list[int] = []
        theirs_at: list[int] = []
        lens: list[int] = []
        kinds = ((at.page_views, offer.page_ptrs, e.pages, offer.pages), (at.slot_views, offer.slot_ptrs, [e.slot],
                                                                          [offer.slot]))
        for views, ptrs, mine, theirs in kinds:
            for view, base in zip(views, ptrs, strict=True):
                row = view.stride(0) * view.element_size()
                for first, count, i in _pairs(mine, theirs):
                    mine_at.append(view.data_ptr() + (first + 1) * row)
                    theirs_at.append(base + (theirs[i] + 1) * row)
                    lens.append(count * row)
        return int(self.engine.batch_transfer_sync_read(offer.session, mine_at, theirs_at, lens))

    def _read_ended(self, room: int, e: Expect, now: float) -> list[Answer]:
        assert e.io is not None and e.offer is not None
        failed = e.io.exception()
        code = e.io.result() if failed is None else None
        late = now - e.taken_at > self.settings.abort_timeout_s / 2
        ok = failed is None and code == 0 and not late
        self._push(e.offer.reply, b"done", Signal(room, self.address, ok))
        self._end(room)
        if ok:
            self.stats["received"] += 1
            return [Answer(e.command, True)]
        why = f"the Transfer Engine read failed ({failed or code})" if not late else \
            "the read ended too late: the prefill worker may have let its pages go"
        return [Answer(e.command, False, why)]

    def _data(self, data: Data, frames: Sequence[zmq.Frame], at: Attached | None, weights: str) -> list[Answer]:
        e = self.expects.get(data.room)
        if e is None or e.state != "waiting":
            _note(f"pair {data.room}: data nobody expects, dropped")
            return []
        placed, size = _place(at, data.pages) if at is not None else ([], 0)
        if at is None or (data.kv, data.slot) != (at.pages.fingerprint, at.slots.fingerprint) \
                or data.weights != weights or data.pages != len(e.pages) or len(frames) != 1 \
                or frames[0].buffer.nbytes != size:
            self._end(data.room)
            return [Answer(e.command, False, "the checkpoint does not fit the expected items (layout, weights, size)")]
        e.placed, e.state = placed, "stage"
        e.io = self.io.submit(_staged_copy, frames[0], size, at.page_views[0].is_cuda)
        return []

    def _staged(self, room: int, e: Expect, at: Attached | None) -> list[Answer]:
        """The data is in a host buffer of this worker's: into the items it goes, unless the pair was
        cancelled meanwhile (nothing was written yet)."""
        assert e.io is not None
        failed = e.io.exception()
        if failed is not None or e.cancelled_at is not None or at is None:
            self._end(room)
            why = "cancelled" if e.cancelled_at is not None else f"no host buffer for the checkpoint: {failed}" \
                if failed is not None else "the stores were detached"
            return [Answer(e.command, False, why)]
        buffer = e.buffer = e.io.result()
        regions = _regions(buffer, e.placed)
        n = len(at.pages.segments)
        e.copy = at.copies.to_device([Job(at.page_views, e.pages, Staging(regions[:n]), range(len(e.pages))),
                                      Job(at.slot_views, [e.slot], Staging(regions[n:]), [0])])
        e.state, e.io = "copy", None
        return []

    def _advance(self, room: int, s: Send, at: Attached | None) -> Answer | None:
        if s.state in ("done", "refuse"):
            ok = s.state == "done" and s.ok
            self.stats["sent" if ok else "refused"] += 1
            return Answer(s.command, ok, "" if ok else "the decode worker did not take the checkpoint")
        if s.state == "offered":
            if self.clock() - s.since > self.settings.abort_timeout_s:
                return Answer(s.command, False, f"the decode worker did not read the checkpoint in "
                                                f"{self.settings.abort_timeout_s} s")
            return None
        if at is None:
            return Answer(s.command, False, "the stores were detached")
        if s.state == "alloc" and s.io is not None and s.io.done():
            if s.io.exception() is not None:
                return Answer(s.command, False, f"no host buffer for the checkpoint: {s.io.exception()}")
            buffer = s.buffer = s.io.result()
            regions = _regions(buffer, s.placed)
            n = len(at.pages.segments)
            pages = s.command.items[at.pages.kind]
            s.copy = at.copies.to_host([
                Job(at.page_views, pages, Staging(regions[:n]), range(len(pages))),
                Job(at.slot_views, s.command.items[at.slots.kind], Staging(regions[n:]), [0])])
            s.state, s.io = "copy", None
        if s.state == "copy" and s.copy is not None and s.copy.ready() and s.buffer is not None:
            header = Data(room, len(s.command.dst_items[at.pages.kind]), at.pages.fingerprint, at.slots.fingerprint,
                          s.weights)
            payload = zmq.Frame(memoryview(s.buffer.numpy()), copy=False, track=True)
            try:
                self._socket(s.endpoint.address).send_multipart([b"data", msgspec.msgpack.encode(header), payload],
                                                                zmq.NOBLOCK, copy=False)
            except zmq.Again:
                return Answer(s.command, False, f"{s.endpoint.address} takes nothing now")
            if payload.tracker is not None:
                self.flying.append((payload.tracker, s.buffer))
            self.stats["sent"] += 1
            return Answer(s.command, True)
        return None

    def _socket(self, address: str) -> zmq.Socket[bytes]:
        s = self.push.get(address)
        if s is None:
            s = self.push[address] = self.zctx.socket(zmq.PUSH)
            s.setsockopt(zmq.LINGER, 0)
            s.setsockopt(zmq.SNDHWM, SEND_QUEUE)
            s.connect(address)
        return s

    def _push(self, address: str, kind: bytes, message: Signal | Offer) -> None:
        try:
            self._socket(address).send_multipart([kind, msgspec.msgpack.encode(message)], zmq.NOBLOCK)
        except zmq.Again:
            _note(f"{address} takes nothing now: {kind.decode()} for pair {message.room} dropped")

    @property
    def busy(self) -> bool:
        return bool(self.expects or self.sends or self.flying)


def _place(at: Attached, pages: int) -> tuple[Placed, int]:
    """Each segment's rows in a checkpoint's host buffer, at aligned offsets: the pages', then the slot's.
    Both sides compute it from the same layout (the fingerprints match)."""
    placed: Placed = []
    size = 0
    for segments, rows in ((at.pages.segments, pages), (at.slots.segments, 1)):
        for seg in segments:
            size = -(-size // ALIGN) * ALIGN
            placed.append((seg, rows, size))
            size += rows * seg.nbytes
    return placed, size


def _regions(buffer: torch.Tensor, placed: Placed) -> list[torch.Tensor]:
    return [buffer[off:off + rows * seg.nbytes].view(seg.dtype).view(rows, seg.elements) for seg, rows, off in placed]


def _host_buffer(size: int, pin: bool) -> torch.Tensor:
    return torch.empty(max(size, 1), dtype=torch.uint8, pin_memory=pin)


def _staged_copy(frame: zmq.Frame, size: int, pin: bool) -> torch.Tensor:
    """A received frame's bytes in a host buffer the items can be copied from (pinned on a GPU)."""
    buffer = _host_buffer(size, pin)
    source = np.frombuffer(frame.buffer, dtype=np.uint8)
    ctypes.memmove(buffer.data_ptr(), source.ctypes.data, size)  # without the GIL
    return buffer


def _pairs(src: Sequence[int], dst: Sequence[int]) -> list[tuple[int, int, int]]:
    """Runs adjacent in both ``src`` and ``dst``: (first source item, count, position)."""
    out: list[tuple[int, int, int]] = []
    for _, count, at in runs(src):
        start = at
        for i in range(at + 1, at + count + 1):
            if i == at + count or dst[i] != dst[i - 1] + 1:
                out.append((src[start], i - start, start))
                start = i
    return out
