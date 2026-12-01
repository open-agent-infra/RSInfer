"""Background ZMQ KV cache event publisher compatible with PAI / vLLM ``kv_events_config``.

Runs its ZMQ ``PUB`` and ``ROUTER`` (replay / snapshot) sockets on a dedicated daemon
thread so the scheduler's step loop never blocks on serialization, network sends, or
replay bursts. Supports multiple scheduling domains (DP ranks) over one shared endpoint
by tagging each ``EventBatch`` with ``[timestamp, events, domain_rank]``.
"""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import queue
import struct
import sys
import threading
import time
from typing import Any
from uuid import uuid4

import msgspec
import zmq

SNAPSHOT_V2_MAX_CHUNK_BLOCKS = 3072
DEFAULT_MAX_JOURNAL_BYTES = 256 * 1024 * 1024
_REPLAY_SEND_TIMEOUT_S = 15.0
_REPLAY_POLL_SLICE_MS = 50
_CORE_EVENT_KEYS = frozenset({
    "type",
    "publisher_epoch",
    "rank",
    "block_hashes",
    "parent_block_hash",
    "token_ids",
    "block_size",
    "medium",
    "namespace",
    "checkpoint_recoverable",
    "lora_id",
    "lora_name",
})


def _pack_token_ids_i32_le(token_ids: Sequence[int]) -> bytes:
    """Encode token IDs as compact little-endian signed 32-bit integers."""
    if not token_ids:
        return b""
    arr = array("i", token_ids)
    if arr.itemsize == 4:
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tobytes()
    return struct.pack(f"<{len(token_ids)}i", *token_ids)


def _unpack_token_ids_i32_le(raw: bytes) -> list[int]:
    """Decode compact little-endian signed 32-bit integer bytes back to a Python int list."""
    if not raw:
        return []
    arr = array("i")
    if arr.itemsize == 4:
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tolist()
    return list(struct.unpack(f"<{len(raw) // 4}i", raw))


@dataclass(slots=True, frozen=True)
class _SnapshotEntry:
    """Memory-compact resident block record (~1.2 KB/block vs ~12 KB/block Python dict+list)."""

    rank: int
    block_hash: Any
    parent_block_hash: Any
    medium: str
    namespace: str
    block_size: int
    checkpoint_recoverable: bool | None
    lora_id: Any
    lora_name: Any
    packed_tokens: bytes
    has_token_ids: bool = False
    has_block_size: bool = False
    has_parent_block_hash: bool = False
    has_namespace: bool = False
    has_checkpoint_recoverable: bool = False
    has_lora_id: bool = False
    has_lora_name: bool = False
    extra: tuple[tuple[str, Any], ...] = ()

    def to_event(self, epoch: str) -> dict[str, Any]:
        ev: dict[str, Any] = {
            "type": "BlockStored",
            "publisher_epoch": epoch,
            "rank": self.rank,
            "block_hashes": [self.block_hash],
            "medium": self.medium,
        }
        if self.has_parent_block_hash:
            ev["parent_block_hash"] = self.parent_block_hash
        if self.has_token_ids:
            ev["token_ids"] = _unpack_token_ids_i32_le(self.packed_tokens)
        if self.has_block_size:
            ev["block_size"] = self.block_size
        if self.has_namespace:
            ev["namespace"] = self.namespace
        if self.has_checkpoint_recoverable:
            ev["checkpoint_recoverable"] = self.checkpoint_recoverable
        if self.has_lora_id:
            ev["lora_id"] = self.lora_id
        if self.has_lora_name:
            ev["lora_name"] = self.lora_name
        for k, v in self.extra:
            ev[k] = v
        return ev


def normalize_endpoint(endpoint: str | None) -> str | None:
    """Normalize PAI/vLLM endpoint strings (e.g. ``tcp://*:`` -> ``tcp://*:0``)."""
    if endpoint is None:
        return None
    cleaned = endpoint.strip()
    if not cleaned:
        return None
    if not cleaned.startswith(("tcp://", "inproc://")):
        raise ValueError("KV event endpoint must use tcp:// or inproc:// transport")
    if cleaned.endswith(":"):
        return cleaned + "0"
    return cleaned


@dataclass(frozen=True)
class Config:
    enable_kv_cache_events: bool = False
    publisher: str = "zmq"
    endpoint: str = "tcp://*:5557"
    replay_endpoint: str | None = None
    buffer_steps: int = 20000
    max_journal_bytes: int = DEFAULT_MAX_JOURNAL_BYTES
    hwm: int = 200000
    max_queue_size: int = 100000
    topic: str = ""
    snapshot_v2_chunk_blocks: int = SNAPSHOT_V2_MAX_CHUNK_BLOCKS

    def __post_init__(self) -> None:
        if self.publisher not in ("zmq", "null"):
            raise ValueError("KV event publisher must be zmq or null")
        if (
            self.buffer_steps < 1
            or self.max_journal_bytes < 1
            or self.hwm < 1
            or self.max_queue_size < 1
            or self.snapshot_v2_chunk_blocks < 1
        ):
            raise ValueError(
                "KV event buffer_steps, max_journal_bytes, hwm, max_queue_size and snapshot_v2_chunk_blocks must be positive"
            )
        if self.enable_kv_cache_events and self.publisher != "null":
            if normalize_endpoint(self.endpoint) is None:
                raise ValueError("KV event publisher requires a non-empty endpoint")
            normalize_endpoint(self.replay_endpoint)


class Publisher:
    """Thread-owned ZMQ PUB/ROUTER with step batching, bounded replay, and snapshot sync.

    PUB frames: ``[topic, uint64_be sequence, MessagePack([ts, events, rank])]``.
    Replay uses DEALER/ROUTER with ``[empty, start_seq_u64]``; each batch returns
    ``[empty, topic, seq_u64, payload]`` followed by the signed ``-1`` end marker.
    ``[empty, b"snapshot-v1"]`` / ``[empty, b"snapshot-v2"]`` return current resident
    block records for recovery when the replay window has expired.
    """

    def __init__(self, config: Config, rank: int = 0) -> None:
        self.config = config
        self.rank = rank
        self.epoch = uuid4().hex
        self.enabled = bool(config.enable_kv_cache_events and config.publisher != "null")
        self.closed = False
        self.dropped_batches = 0
        self.pub_endpoint: str | None = None
        self.replay_endpoint: str | None = None

        self._lock = threading.Lock()
        self._sequence = 0
        self._snapshot: dict[tuple[int, str, bytes | str], _SnapshotEntry] = {}
        self._journal: deque[tuple[int, bytes]] = deque()
        self._journal_bytes = 0
        self._staging: dict[int, list[dict[str, Any]]] = {}

        self._queue: queue.Queue[tuple[int, int, float, list[dict[str, Any]]] | None] = queue.Queue(
            maxsize=config.max_queue_size
        )
        self._next_sequence = 0
        self._snapshot_id = 0
        self._dropped_gap = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if not self.enabled:
            return

        ready = threading.Event()
        startup_error: list[BaseException] = []
        self._thread = threading.Thread(
            target=self._run,
            args=(ready, startup_error),
            name="kv-event-pub",
            daemon=True,
        )
        self._thread.start()
        ready.wait()
        if startup_error:
            self._thread.join(timeout=2.0)
            self._thread = None
            raise startup_error[0]

    @property
    def sequence(self) -> int:
        with self._lock:
            return self._sequence

    @property
    def snapshot(self) -> dict[tuple[int, str, bytes | str], dict[str, Any]]:
        with self._lock:
            items = list(self._snapshot.items())
        return {k: v.to_event(self.epoch) for k, v in items}

    @property
    def journal(self) -> list[tuple[int, bytes]]:
        with self._lock:
            return list(self._journal)

    def emit(self, event: dict[str, Any], rank: int | None = None) -> None:
        """Stage a single event on the scheduler thread for the current step's batch."""
        if self.closed:
            raise RuntimeError("KV event publisher is closed")
        if not self.enabled:
            return
        r = self.rank if rank is None else rank
        self._staging.setdefault(r, []).append(event)

    def flush(self, rank: int | None = None, timestamp: float | None = None) -> None:
        """Commit staged events as one batch per domain to the background publisher queue."""
        if self.closed:
            raise RuntimeError("KV event publisher is closed")
        if not self.enabled or not self._staging:
            return
        ts = time.time() if timestamp is None else timestamp
        ranks = [rank] if rank is not None else sorted(self._staging)
        for r in ranks:
            events = self._staging.pop(r, None)
            if events:
                self._enqueue(r, ts, events)

    def publish(self, events: list[dict[str, Any]], timestamp: float, rank: int | None = None) -> None:
        """Enqueue a complete batch immediately (used by direct callers and tests)."""
        if self.closed:
            raise RuntimeError("KV event publisher is closed")
        if not self.enabled or not events:
            return
        r = self.rank if rank is None else rank
        self._enqueue(r, timestamp, events)

    def _build_snapshot_entries(
        self, rank: int, ev: dict[str, Any]
    ) -> list[tuple[tuple[int, str, bytes | str], _SnapshotEntry]]:
        medium = sys.intern(str(ev.get("medium") or ""))
        hashes = ev.get("block_hashes") or ()
        if not hashes:
            return []
        has_ns = "namespace" in ev
        namespace = sys.intern(str(ev.get("namespace") or "")) if has_ns else ""
        has_bs = "block_size" in ev
        block_size = int(ev.get("block_size") or 0)
        has_parent = "parent_block_hash" in ev
        parent: bytes | str | None = ev.get("parent_block_hash")
        has_rec = "checkpoint_recoverable" in ev
        rec_raw = ev.get("checkpoint_recoverable")
        rec: bool | None = None if rec_raw is None else bool(rec_raw)
        has_lora_id = "lora_id" in ev
        lora_id = ev.get("lora_id")
        has_lora_name = "lora_name" in ev
        lora_name = ev.get("lora_name")
        has_tokens = "token_ids" in ev
        token_ids = ev.get("token_ids") or ()
        extra_items = tuple((k, v) for k, v in ev.items() if k not in _CORE_EVENT_KEYS)

        out: list[tuple[tuple[int, str, bytes | str], _SnapshotEntry]] = []
        if len(hashes) == 1:
            bh = hashes[0]
            key_bh: bytes | str = bh if isinstance(bh, (bytes, str)) else str(bh)
            packed = _pack_token_ids_i32_le(token_ids) if has_tokens and token_ids else b""
            eff_bs = block_size if block_size > 0 else len(token_ids)
            out.append((
                (rank, medium, key_bh),
                _SnapshotEntry(
                    rank=rank,
                    block_hash=bh,
                    parent_block_hash=parent,
                    medium=medium,
                    namespace=namespace,
                    block_size=eff_bs,
                    checkpoint_recoverable=rec,
                    lora_id=lora_id,
                    lora_name=lora_name,
                    packed_tokens=packed,
                    has_token_ids=has_tokens,
                    has_block_size=has_bs,
                    has_parent_block_hash=has_parent,
                    has_namespace=has_ns,
                    has_checkpoint_recoverable=has_rec,
                    has_lora_id=has_lora_id,
                    has_lora_name=has_lora_name,
                    extra=extra_items,
                ),
            ))
            return out

        # Multi-block BlockStored: pack the contiguous token array once, then slice raw bytes per block.
        all_packed = _pack_token_ids_i32_le(token_ids) if (block_size > 0 and token_ids) else b""
        stride_bytes = block_size * 4
        cur_parent: Any = parent
        for idx, bh in enumerate(hashes):
            key_bh = bh if isinstance(bh, (bytes, str)) else str(bh)
            end_byte = (idx + 1) * stride_bytes
            packed_slice = (
                all_packed[idx * stride_bytes:end_byte]
                if stride_bytes > 0 and len(all_packed) >= end_byte
                else b""
            )
            out.append((
                (rank, medium, key_bh),
                _SnapshotEntry(
                    rank=rank,
                    block_hash=bh,
                    parent_block_hash=cur_parent,
                    medium=medium,
                    namespace=namespace,
                    block_size=block_size,
                    checkpoint_recoverable=rec,
                    lora_id=lora_id,
                    lora_name=lora_name,
                    packed_tokens=packed_slice,
                    has_token_ids=True,
                    has_block_size=has_bs,
                    has_parent_block_hash=True,
                    has_namespace=has_ns,
                    has_checkpoint_recoverable=has_rec,
                    has_lora_id=has_lora_id,
                    has_lora_name=has_lora_name,
                    extra=extra_items,
                ),
            ))
            cur_parent = bh
        return out

    def _enqueue(self, rank: int, timestamp: float, events: list[dict[str, Any]]) -> None:
        stamped = [{**ev, "publisher_epoch": self.epoch} for ev in events]
        # Pre-pack snapshot entries outside the lock so scheduler thread never blocks snapshot reads.
        ops: list[tuple[str, Any]] = []
        for ev in stamped:
            kind = ev.get("type")
            if kind == "AllBlocksCleared":
                ops.append(("clear", None))
            elif kind == "BlockRemoved":
                medium = str(ev.get("medium") or "")
                keys = [
                    (rank, medium, bh if isinstance(bh, (bytes, str)) else str(bh))
                    for bh in ev.get("block_hashes", ())
                ]
                ops.append(("remove", keys))
            elif kind == "BlockStored":
                ops.append(("store", self._build_snapshot_entries(rank, ev)))
        with self._lock:
            for op, payload in ops:
                if op == "clear":
                    for k in [key for key in self._snapshot if key[0] == rank]:
                        del self._snapshot[k]
                elif op == "remove":
                    for key in payload:
                        self._snapshot.pop(key, None)
                elif op == "store":
                    for key, entry in payload:
                        self._snapshot[key] = entry
            self._next_sequence += 1
            try:
                self._queue.put_nowait((self._dropped_gap, rank, timestamp, stamped))
                self._dropped_gap = 0
            except queue.Full:
                self.dropped_batches += 1
                self._dropped_gap += 1

    def drain(self, timeout: float = 2.0) -> bool:
        """Wait until all previously enqueued batches have been published."""
        if not self.enabled or self._thread is None:
            return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.001)
        return self._queue.unfinished_tasks == 0

    def service_replay(self) -> bool:
        """Compatibility no-op: replay is served continuously by the background thread."""
        return self.enabled and self.replay_endpoint is not None

    def _send_replay_frame(self, sock: zmq.Socket[Any], frames: list[bytes], deadline: float) -> bool:
        """Send one ROUTER reply frame with POLLOUT pacing so large snapshot-v2 bursts never drop chunks."""
        while not self._stop.is_set():
            try:
                sock.send_multipart(frames, flags=zmq.NOBLOCK)
                return True
            except zmq.Again:
                remaining_ms = int((deadline - time.monotonic()) * 1000)
                if remaining_ms <= 0:
                    return False
                sock.poll(min(_REPLAY_POLL_SLICE_MS, remaining_ms), zmq.POLLOUT)
            except zmq.ZMQError as exc:
                if exc.errno == zmq.EHOSTUNREACH:
                    return False
                raise
        return False

    def _run(self, ready: threading.Event, startup_error: list[BaseException]) -> None:
        context = zmq.Context.instance()
        pub_sock: zmq.Socket[Any] | None = None
        replay: zmq.Socket[Any] | None = None
        try:
            pub_ep = normalize_endpoint(self.config.endpoint)
            assert pub_ep is not None
            pub: zmq.Socket[Any] = context.socket(zmq.PUB)
            pub_sock = pub
            pub.setsockopt(zmq.SNDHWM, self.config.hwm)
            pub.bind(pub_ep)
            self.pub_endpoint = pub.getsockopt_string(zmq.LAST_ENDPOINT)

            rep_ep = normalize_endpoint(self.config.replay_endpoint)
            if rep_ep is not None:
                rep_sock: zmq.Socket[Any] = context.socket(zmq.ROUTER)
                replay = rep_sock
                rep_sock.setsockopt(zmq.ROUTER_MANDATORY, 1)
                rep_sock.setsockopt(zmq.SNDHWM, max(4096, 2 * (self.config.buffer_steps + 1)))
                rep_sock.bind(rep_ep)
                self.replay_endpoint = rep_sock.getsockopt_string(zmq.LAST_ENDPOINT)
            print(
                f"core.state.events: PUB={self.pub_endpoint} REPLAY={self.replay_endpoint or 'off'} "
                f"topic={self.config.topic!r} epoch={self.epoch[:8]}",
                file=sys.stderr,
                flush=True,
            )
        except BaseException as exc:
            if pub_sock is not None:
                pub_sock.close(linger=0)
            if replay is not None:
                replay.close(linger=0)
            startup_error.append(exc)
            ready.set()
            return

        ready.set()
        topic_bytes = self.config.topic.encode()
        try:
            while not self._stop.is_set():
                did_work = False
                # Drain up to 64 queued event batches before checking replay.
                for _ in range(64):
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        if item is None:
                            return
                        gap, rank, ts, events = item
                        self._publish_one(pub, topic_bytes, gap, rank, ts, events)
                        did_work = True
                    finally:
                        self._queue.task_done()
                if replay is not None and replay.poll(0 if did_work else 5):
                    self._service_one_replay(replay, topic_bytes)
                elif not did_work and replay is None:
                    try:
                        item = self._queue.get(timeout=0.005)
                    except queue.Empty:
                        continue
                    try:
                        if item is None:
                            return
                        gap, rank, ts, events = item
                        self._publish_one(pub, topic_bytes, gap, rank, ts, events)
                    finally:
                        self._queue.task_done()
        finally:
            pub.close(linger=0)
            if replay is not None:
                replay.close(linger=0)

    def _publish_one(
        self,
        pub: zmq.Socket[Any],
        topic_bytes: bytes,
        gap: int,
        rank: int,
        timestamp: float,
        events: list[dict[str, Any]],
    ) -> None:
        payload = msgspec.msgpack.encode([timestamp, events, rank])
        with self._lock:
            seq = self._sequence + gap
            self._journal.append((seq, payload))
            self._journal_bytes += len(payload)
            while len(self._journal) > self.config.buffer_steps or (
                self._journal_bytes > self.config.max_journal_bytes and len(self._journal) > 1
            ):
                _, evicted = self._journal.popleft()
                self._journal_bytes -= len(evicted)
            self._sequence = seq + 1
        try:
            pub.send_multipart([topic_bytes, seq.to_bytes(8, "big"), payload], flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    def _service_one_replay(self, sock: zmq.Socket[Any], topic_bytes: bytes) -> None:
        frames = sock.recv_multipart()
        if len(frames) != 3 or frames[1] != b"":
            return
        identity, _, start_bytes = frames
        end_frame = [identity, b"", b"", (-1).to_bytes(8, "big", signed=True), b""]
        deadline = time.monotonic() + _REPLAY_SEND_TIMEOUT_S

        if start_bytes == b"status-v1":
            with self._lock:
                seq = self._next_sequence
                blocks = len(self._snapshot)
            payload = msgspec.msgpack.encode({
                "epoch": self.epoch,
                "next_sequence": seq,
                "rank": self.rank,
                "blocks": blocks,
            })
            if self._send_replay_frame(sock, [identity, b"", b"status-v1", payload], deadline):
                self._send_replay_frame(sock, end_frame, deadline)
            return

        if start_bytes == b"snapshot-v2":
            with self._lock:
                seq = self._next_sequence
                self._snapshot_id += 1
                snap_id = self._snapshot_id
                entries = list(self._snapshot.values())

            by_rank: dict[int, list[_SnapshotEntry]] = {}
            rank_block_sizes: dict[int, int] = {}
            for entry in entries:
                if entry.lora_id is not None or entry.lora_name is not None:
                    continue
                if not isinstance(entry.block_hash, bytes):
                    continue
                bsize = entry.block_size
                if bsize <= 0 or len(entry.packed_tokens) != bsize * 4:
                    continue
                ev_rank = entry.rank
                prev_bsize = rank_block_sizes.get(ev_rank, 0)
                if prev_bsize == 0:
                    rank_block_sizes[ev_rank] = bsize
                elif bsize != prev_bsize:
                    continue
                by_rank.setdefault(ev_rank, []).append(entry)

            chunk_limit = self.config.snapshot_v2_chunk_blocks
            ranked_chunks: list[tuple[int, int, list[_SnapshotEntry]]] = []
            if not by_rank:
                ranked_chunks.append((self.rank, 0, []))
            else:
                for ev_rank in sorted(by_rank):
                    r_entries = by_rank[ev_rank]
                    r_bsize = rank_block_sizes.get(ev_rank, 0)
                    for i in range(0, len(r_entries), chunk_limit):
                        ranked_chunks.append((ev_rank, r_bsize, r_entries[i:i + chunk_limit]))
            total_chunks = len(ranked_chunks)
            total_eligible = sum(len(v) for v in by_rank.values())
            seq_bytes = seq.to_bytes(8, "big")
            for idx, (ev_rank, r_bsize, batch) in enumerate(ranked_chunks):
                chunk_blocks = [
                    [
                        e.block_hash,
                        e.parent_block_hash if isinstance(e.parent_block_hash, bytes) else None,
                        e.medium,
                        e.namespace,
                        e.checkpoint_recoverable,
                        e.packed_tokens,
                    ]
                    for e in batch
                ]
                payload = msgspec.msgpack.encode({
                    "v": 2,
                    "epoch": self.epoch,
                    "rank": ev_rank,
                    "snapshot_id": snap_id,
                    "next_sequence": seq,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "compression": "none",
                    "block_size": r_bsize if batch else 0,
                    "blocks": chunk_blocks,
                })
                if not self._send_replay_frame(sock, [identity, b"", b"snapshot-v2", seq_bytes, payload], deadline):
                    print(
                        f"core.state.events: snapshot-v2 send timed out at chunk {idx}/{total_chunks} "
                        f"(blocks={total_eligible})",
                        file=sys.stderr,
                        flush=True,
                    )
                    return
            self._send_replay_frame(sock, end_frame, deadline)
            return

        if start_bytes == b"snapshot-v1":
            with self._lock:
                seq = self._next_sequence
                entries = list(self._snapshot.values())
            events = [e.to_event(self.epoch) for e in entries]
            payload = msgspec.msgpack.encode(
                {"epoch": self.epoch, "next_sequence": seq, "events": events, "rank": self.rank}
            )
            if self._send_replay_frame(sock, [identity, b"", b"snapshot-v1", seq.to_bytes(8, "big"), payload], deadline):
                self._send_replay_frame(sock, end_frame, deadline)
            return

        if len(start_bytes) != 8:
            return
        start = int.from_bytes(start_bytes, "big")
        with self._lock:
            entries_j = [(s, p) for s, p in self._journal if s >= start]
        for seq, payload in entries_j:
            if not self._send_replay_frame(sock, [identity, b"", topic_bytes, seq.to_bytes(8, "big"), payload], deadline):
                return
        self._send_replay_frame(sock, end_frame, deadline)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._stop.set()
        if self._thread is not None:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._thread.join(timeout=2.0)
            self._thread = None
