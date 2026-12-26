"""The real ring codec over a byte array plus real Linux mappings, OFD and flock."""
from __future__ import annotations

from collections import deque
from itertools import permutations
import os
from pathlib import Path
import struct
import subprocess
import sys
from threading import Event
import time
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule
import pytest

from core.ipc import stream as s
from core.ipc.config import IpcTunables
from tests.framework.formal.replay import controls, trace


class RingMachine(RuleBasedStateMachine):
    """Model absolute occupied intervals independently of the on-wire marker."""
    @initialize(cap=st.integers(16, 95))
    def start(self, cap: int) -> None:
        self.cap = cap
        buf = memoryview(bytearray(s._HEADER + cap))
        struct.pack_into("<Q", buf, s._O_CAP, cap)
        self.ring = s._Ring(cast(Any, SimpleNamespace(buf=buf)), False)
        self.writer = s.ShmWriter.__new__(s.ShmWriter)
        self.reader = s.ShmReader.__new__(s.ShmReader)
        self.reader._ring = self.writer._ring = self.ring
        self.reader._tun = self.writer._tun = IpcTunables()
        self.reader._replaceable = True
        self.reader._gen = 0
        self.gen = 0
        self.replace()
        self.h = self.t = 0
        self.messages: deque[tuple[int, int, bytes]] = deque()

    @rule()
    def replace(self) -> None:
        self.gen += 1
        self.writer._gen = self.gen
        self.ring.set_u64(s._O_WGEN, self.gen)

    @rule(data=st.binary(max_size=100))
    def write(self, data: bytes) -> None:
        size = 8 * (1 + (len(data)+7)//8)
        if size > self.cap:
            with pytest.raises(ValueError):
                self.writer.write(data, 0)
            return
        boundary = (self.h//self.cap+1)*self.cap
        begin = self.h if self.h+size <= boundary else boundary
        if begin+size > self.t+self.cap:
            with pytest.raises(TimeoutError):
                self.writer.write(data, 0)
            if begin <= self.t+self.cap:
                self.h = begin
            return
        self.writer.write(data, 0)
        self.h = begin+size
        self.messages.append((self.h, self.gen, data))

    @rule()
    def read(self) -> None:
        payload = self.reader.read(0)
        if self.messages:
            self.t, gen, wanted = self.messages.popleft()
            assert payload == wanted and self.reader.writer_generation == gen
        else:
            self.t = self.h
            assert payload is None

    @invariant()
    def physical(self) -> None:
        assert self.h == self.ring.u64(s._O_HEAD)
        assert self.t == self.ring.u64(s._O_TAIL)
        assert 0 <= self.h-self.t <= self.cap
        assert self.reader.has_data() == (self.h != self.t)

    def teardown(self) -> None:
        while self.messages or self.h != self.t:
            self.read()
            self.physical()


TestRing = RingMachine.TestCase
TestRing.settings = settings(max_examples=110, stateful_step_count=55, deadline=None, derandomize=True)


@pytest.mark.parametrize("case", controls("ShmRing", witnesses_only=True))
def test_ring_projection(case: str) -> None:
    machine = RingMachine()
    machine.start(32)
    for step in trace("ShmRing", case):
        op = step["op"]
        if op == "move":
            machine.replace()
        elif op in {"pad", "write"}:
            machine.write(b"a" * (8*(step["n"]-1)))
        elif op == "read":
            machine.read()
        elif op == "skip" and not machine.messages:
            machine.read()
        # A single concrete read may combine a MARK skip and its successor.
        assert machine.h == step["h"]*8
        if op != "skip":
            machine.physical()
    machine.teardown()


@pytest.mark.parametrize("crash", [False, True])
def test_last_publication_between_empty_read_and_peer_end(monkeypatch: pytest.MonkeyPatch, crash: bool) -> None:
    reader = s.ShmReader(f"formal-{uuid4().hex}", IpcTunables(shm_capacity=64))
    try:
        ring = reader._ring
        load = ring.u64
        armed = True

        def interrupt(off: int) -> int:
            nonlocal armed
            value = load(off)
            if armed and off == s._O_TAIL:
                armed = False
                subprocess.run([sys.executable, "-c", """
import os, sys
from core.ipc.stream import ShmWriter
from core.ipc.config import IpcTunables
writer = ShmWriter(sys.argv[1], IpcTunables())
writer.write(b'last', 0)
if sys.argv[2] == 'True':
    os._exit(0)
writer.close()
""", reader.name, str(crash)], check=True, env={**os.environ, "PYTHONPATH": str(Path(s.__file__).parents[2])})
                if crash:
                    struct.pack_into("<d", ring.buf, s._O_WBEAT, time.monotonic()-10)
            return value

        monkeypatch.setattr(ring, "u64", interrupt)
        assert reader.read(0) == b"last"
        with pytest.raises(s.PeerLost if crash else s.StreamClosed):
            reader.read(0)
    finally:
        reader.close()


def test_real_descriptor_lifetime_fence_and_released_heartbeat(monkeypatch: pytest.MonkeyPatch) -> None:
    # Shared tracker in one process: the owner retains the registration.
    monkeypatch.setattr(s, "resource_tracker", SimpleNamespace(unregister=lambda *_: None))
    tun = IpcTunables(shm_capacity=64, heartbeat_interval_s=30, peer_timeout_s=1)
    reader = s.ShmReader(f"formal-{uuid4().hex}", tun, replaceable=True)
    first = s.ShmWriter(reader.name, tun)
    ring = reader._ring
    try:
        first.write(b"old", 0)
        struct.pack_into("<d", ring.buf, s._O_WBEAT, time.monotonic()-5)
        with pytest.raises(s.RingBusy):
            s.ShmWriter(reader.name, tun)
        assert ring.held(s._L_WRITER) and not ring.gone(s._O_WBEAT, s._L_WRITER, 1)
        ring.set_u64(s._O_WGEN, 2)
        with pytest.raises(s.PeerLost):
            first.write(b"stale", 0)
        first._beat()
        assert ring.peer_lost(s._O_WBEAT, 1)
        first.close()
        first._hb.join(1)
        assert not first._hb.is_alive() and not ring.u64(s._O_WCLOSED)
        assert ring.gone(s._O_WBEAT, s._L_WRITER, 1)
        second = s.ShmWriter(reader.name, tun)
        try:
            second.write(b"new", 0)
            assert reader.read(0) == b"old" and reader.writer_generation == 1
            assert reader.read(0) == b"new" and reader.writer_generation == 3
        finally:
            second.close()
    finally:
        reader.close()
        reader._hb.join(1)
        assert not reader._hb.is_alive()


@pytest.mark.parametrize("writer_end", [False, True])
def test_close_after_heartbeat_selected_before_store(monkeypatch: pytest.MonkeyPatch, writer_end: bool) -> None:
    # Force the thread to pass its stop check, then release its buffer before pack_into.
    monkeypatch.setattr(s, "resource_tracker", SimpleNamespace(unregister=lambda *_: None))
    tun = IpcTunables(shm_capacity=64, heartbeat_interval_s=0.005)
    reader = s.ShmReader(f"formal-{uuid4().hex}", tun, replaceable=True)
    end = s.ShmWriter(reader.name, tun) if writer_end else reader
    started, resume, attempted = Event(), Event(), Event()
    beat = end._ring.beat

    def blocked(off: int) -> None:
        started.set()
        assert resume.wait(3)
        try:
            beat(off)
        finally:
            attempted.set()

    monkeypatch.setattr(end._ring, "beat", blocked)
    try:
        assert started.wait(3)
        end.close()
        resume.set()
        end._hb.join(3)
        assert attempted.is_set() and not end._hb.is_alive()
        if writer_end:
            successor = s.ShmWriter(reader.name, tun)
            try:
                successor.write(b"live", 0)
                assert reader.read(0) == b"live" and reader.writer_generation == 2
            finally:
                successor.close()
    finally:
        resume.set()
        if writer_end:
            reader.close()


def frame(key: int, seq: int = 0, end: bool = False) -> bytes:
    return s._FRAME.pack(key, 0, seq, int(end)) + (b"" if end else bytes([key, seq]))


class Input:
    def __init__(self) -> None:
        self.data: deque[bytes] = deque()

    def poll(self, *args: Any) -> bool:
        return bool(self.data)

    def recv(self) -> bytes:
        return self.data.popleft()


def mux(limit: int = 1024) -> tuple[s.TcpReader, Input]:
    stream = s.TcpReader.__new__(s.TcpReader)
    sock = Input()
    stream._sock = cast(Any, sock)
    stream._link = cast(Any, SimpleNamespace(update=lambda: None))
    stream._replaceable = True
    stream._tun = IpcTunables(peer_timeout_s=1, stream_hold_bytes=limit)
    stream._ready = deque()
    stream._later = {}
    stream._broken = stream._current = None
    stream.writer_generation = stream._held = 0
    stream._frame(frame(1))
    stream._looked = s.time.monotonic()
    assert stream.read(0) == b"\x01\x00"
    return stream, sock


def test_tcp_per_producer_fifo_and_minimum_buffered_successor() -> None:
    for order in set(permutations([1, 1, 2, 2, 3, 3])):
        reader, sock = mux()
        seen: dict[int, int] = {1: 1, 2: 0, 3: 0}
        for i in order:
            sock.data.append(frame(i, seen[i], seen[i] == (2 if i == 1 else 1)))
            seen[i] += 1
        out: list[tuple[bytes, int]] = []
        while (payload := reader.read(0)) is not None:
            out.append((payload, reader.writer_generation))
        # A later key may arrive first after a close. A producer already
        # buffered when its predecessor closed must never be skipped.
        keys = [1, 2, 3] if order.index(2) < max(order.index(3), 5-order[::-1].index(1)) else [1, 3]
        assert out == [(bytes([i, int(i == 1)]), k) for k, i in enumerate(keys, 1)]
        assert reader._held == 0 and not reader._later


def test_tcp_quiet_uses_active_polls_and_overflow_is_permanent(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(s, "time", SimpleNamespace(monotonic=lambda: now[0]))
    reader, sock = mux(len(frame(2)))
    sock.data.append(frame(2))
    now[0] = 10
    # timeout zero uses a strict deadline comparison.
    def poll() -> bytes | None:
        return reader.read(-1)

    assert poll() is None and reader._quiet == 0 and reader._held == len(frame(2))
    for delta in (0.75, 3, 0.75):
        now[0] += delta
        assert poll() is None
    now[0] += 0.5
    assert poll() == b"\x02\x00" and reader.writer_generation == 2
    sock.data.extend([frame(1, 1), frame(2, 1)])
    assert poll() == b"\x02\x01"
    sock.data.append(frame(2, 3))
    with pytest.raises(s.PeerLost, match="expected #2"):
        poll()
    reader, sock = mux(len(frame(2)))
    sock.data.extend([frame(2), frame(2, 1)])
    for _ in range(2):
        with pytest.raises(s.PeerLost, match="later producer"):
            poll()
        assert not reader._later and reader._held == 0 and reader.has_data()


@pytest.mark.parametrize("case", controls("TcpMux", witnesses_only=True))
def test_real_demultiplexer_held_byte_accounting(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.]
    monkeypatch.setattr(s, "time", SimpleNamespace(monotonic=lambda: now[0]))
    # One header is one model unit. Give data exactly one header worth of payload.
    unit = s._FRAME.size
    reader, _ = mux(5*unit)
    seq = {1: 1, 2: 0, 3: 0}
    for state in trace("TcpMux", case)[1:]:
        op, who = state["op"], state["who"]
        if op == "frame":
            close = seq[who] > int(who == 1)
            raw = frame(who, seq[who], close)
            if not close:
                raw = raw.ljust(unit*2, b"x")
            if state["broken"]:
                with pytest.raises(s.PeerLost):
                    reader._frame(raw)
            else:
                assert reader._frame(raw) == (who == state["cur"])
            seq[who] += 1
        elif op == "poll":
            now[0] += 0.6
            reader._look()
        elif op == "adopt":
            assert reader._closed or reader._quiet > reader._tun.peer_timeout_s
            reader._replace()
        assert reader._current == (state["cur"], 0)
        assert reader._held == unit*state["held"]
        assert bool(reader._broken) == state["broken"]
