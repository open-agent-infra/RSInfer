"""Wire, replay, wildcard endpoint, and multi-DP tests for ``core.state.events``."""

from __future__ import annotations

import queue
import time
import uuid

import msgspec
import pytest
import zmq

from core.state.events.publisher import Config, Publisher


def test_replay_retains_immutable_batches_and_exposes_expired_sequence() -> None:
    name = uuid.uuid4().hex
    config = Config(
        enable_kv_cache_events=True,
        endpoint=f"inproc://pub-{name}",
        replay_endpoint=f"inproc://replay-{name}",
        buffer_steps=2,
    )
    publisher = Publisher(config, rank=3)
    client = zmq.Context.instance().socket(zmq.DEALER)
    client.setsockopt(zmq.RCVTIMEO, 1000)
    assert publisher.replay_endpoint is not None
    client.connect(publisher.replay_endpoint)
    try:
        event: dict[str, object] = {"type": "BlockRemoved", "block_hashes": [42], "medium": "CPU"}
        for ts in range(3):
            publisher.publish([event], float(ts))
        event["medium"] = "GPU"
        assert publisher.drain()
        client.send_multipart([b"", (0).to_bytes(8, "big")])
        received = [client.recv_multipart() for _ in range(3)]
        assert [int.from_bytes(f[2], "big", signed=True) for f in received] == [1, 2, -1]
        assert received[0][:2] == [b"", b""]
        assert msgspec.msgpack.decode(received[0][3]) == [
            1.0,
            [{"type": "BlockRemoved", "block_hashes": [42], "medium": "CPU", "publisher_epoch": publisher.epoch}],
            3,
        ]
        assert received[-1] == [b"", b"", b"\xff" * 8, b""]
        # A malformed replay must not kill the publisher or change its sequence.
        client.send_multipart([b"", b"bad"])
        time.sleep(0.02)
        assert publisher.sequence == 3
    finally:
        client.close(linger=0)
        publisher.close()


def test_disabled_publisher_does_not_bind_or_retain_events() -> None:
    publisher = Publisher(Config(endpoint="invalid endpoint"))
    publisher.publish([{"type": "AllBlocksCleared"}], 0)
    assert not publisher.journal
    assert publisher.pub_endpoint is None
    assert not publisher.service_replay()
    publisher.close()
    with pytest.raises(RuntimeError, match="closed"):
        publisher.publish([], 0)


@pytest.mark.parametrize("kwargs", [
    {"hwm": 0},
    {"buffer_steps": -1},
    {"max_queue_size": 0},
    {"publisher": "unknown"},
    {"enable_kv_cache_events": True, "endpoint": "ipc:///tmp/forbidden.sock"},
    {"enable_kv_cache_events": True, "replay_endpoint": "ipc:///tmp/forbidden.sock"},
])
def test_reject_unbounded_or_unknown_configuration(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Config(**kwargs)  # type: ignore[arg-type]


def test_pai_vllm_wildcard_replay_endpoint_binds_ephemeral_port_and_replays() -> None:
    """PAI/vLLM configs such as ``replay_endpoint: 'tcp://*:'`` bind cleanly to an ephemeral port."""
    config = Config(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint="tcp://*:",
        replay_endpoint="tcp://*:",
        buffer_steps=20000,
        hwm=200000,
    )
    publisher = Publisher(config)
    assert publisher.pub_endpoint is not None and ":0" not in publisher.pub_endpoint
    assert publisher.replay_endpoint is not None and ":0" not in publisher.replay_endpoint
    port = publisher.replay_endpoint.rsplit(":", 1)[1]
    client = zmq.Context.instance().socket(zmq.DEALER)
    client.setsockopt(zmq.RCVTIMEO, 2000)
    client.connect(f"tcp://127.0.0.1:{port}")
    try:
        publisher.emit({"type": "BlockStored", "block_hashes": [b"\x01" * 32, b"\x02" * 32],
                        "parent_block_hash": None, "token_ids": [1, 2, 3, 4], "block_size": 2,
                        "lora_id": None, "lora_name": None, "medium": "GPU"}, rank=0)
        publisher.emit({"type": "BlockStored", "block_hashes": [b"\x03" * 32],
                        "parent_block_hash": None, "token_ids": [5, 6], "block_size": 2,
                        "lora_id": None, "lora_name": None, "medium": "GPU"}, rank=1)
        publisher.flush()
        assert publisher.drain()

        # Verify multi-domain (DP) isolation: clearing rank 0 keeps rank 1's snapshot intact.
        publisher.emit({"type": "AllBlocksCleared"}, rank=0)
        publisher.flush(rank=0)
        assert publisher.drain()

        client.send_multipart([b"", b"snapshot-v1"])
        frames = client.recv_multipart()
        assert frames[:2] == [b"", b"snapshot-v1"]
        snap = msgspec.msgpack.decode(frames[3])
        assert snap["epoch"] == publisher.epoch
        assert [ev["block_hashes"] for ev in snap["events"]] == [[b"\x03" * 32]]
        assert client.recv_multipart()[2] == b"\xff" * 8
    finally:
        client.close(linger=0)
        publisher.close()


def test_snapshot_recovers_directory_after_replay_window_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    name = uuid.uuid4().hex
    publisher = Publisher(Config(
        enable_kv_cache_events=True,
        endpoint=f"inproc://pub-{name}",
        replay_endpoint=f"inproc://replay-{name}",
        buffer_steps=1,
    ))
    client = zmq.Context.instance().socket(zmq.DEALER)
    client.setsockopt(zmq.RCVTIMEO, 1000)
    client.connect(f"inproc://replay-{name}")
    try:
        publisher.publish([{"type": "BlockStored", "block_hashes": ["a"], "medium": "CPU"}], 1)
        publisher.publish([{"type": "BlockStored", "block_hashes": ["b"], "medium": "CPU"}], 2)
        def full(item: object) -> None:
            raise queue.Full

        with monkeypatch.context() as patch:
            patch.setattr(publisher._queue, "put_nowait", full)
            publisher.emit({"type": "BlockRemoved", "block_hashes": ["a"], "medium": "CPU"})
            publisher.flush(timestamp=3)
        assert publisher.dropped_batches == 1
        assert publisher.drain()
        client.send_multipart([b"", b"snapshot-v1"])
        frames = client.recv_multipart()
        assert frames[:3] == [b"", b"snapshot-v1", (3).to_bytes(8, "big")]
        snapshot = msgspec.msgpack.decode(frames[3])
        assert snapshot["epoch"] == publisher.epoch
        assert snapshot["next_sequence"] == 3
        assert [event["block_hashes"] for event in snapshot["events"]] == [["b"]]
        assert client.recv_multipart()[2] == b"\xff" * 8
        publisher.publish([{"type": "AllBlocksCleared"}], 4)
        assert publisher.drain()
        assert not publisher.snapshot
        assert publisher.journal[-1][0] == 3
    finally:
        client.close(linger=0)
        publisher.close()


def test_tcp_subscriber_receives_the_same_wire_batch_retained_for_replay() -> None:
    publisher = Publisher(Config(
        enable_kv_cache_events=True,
        endpoint="tcp://127.0.0.1:*",
        replay_endpoint=None,
        topic="cache",
    ))
    subscriber = zmq.Context.instance().socket(zmq.SUB)
    subscriber.setsockopt(zmq.SUBSCRIBE, b"cache")
    assert publisher.pub_endpoint is not None
    subscriber.connect(publisher.pub_endpoint)
    try:
        deadline = time.monotonic() + 2
        while True:
            publisher.publish([{"type": "AllBlocksCleared"}], 123.0)
            if subscriber.poll(10):
                break
            assert time.monotonic() < deadline
        topic, sequence, payload = subscriber.recv_multipart()
        assert topic == b"cache" and len(sequence) == 8
        seq = int.from_bytes(sequence, "big")
        assert dict(publisher.journal)[seq] == payload
        assert msgspec.msgpack.decode(payload) == [
            123.0,
            [{"type": "AllBlocksCleared", "publisher_epoch": publisher.epoch}],
            0,
        ]
    finally:
        subscriber.close(linger=0)
        publisher.close()


def _recv_until_end(sock: zmq.Socket[bytes]) -> list[list[bytes]]:
    frames: list[list[bytes]] = []
    while True:
        msg = sock.recv_multipart()
        if len(msg) == 4 and msg[0] == b"" and msg[1] == b"" and msg[2] == b"\xff" * 8 and msg[3] == b"":
            return frames
        frames.append(msg)


def _unpack_i32_le(raw: bytes) -> list[int]:
    import struct
    assert len(raw) % 4 == 0
    return list(struct.unpack(f"<{len(raw) // 4}i", raw))


def test_status_v1_and_empty_snapshot_v2() -> None:
    name = uuid.uuid4().hex
    publisher = Publisher(Config(
        enable_kv_cache_events=True,
        endpoint=f"inproc://pub-{name}",
        replay_endpoint=f"inproc://replay-{name}",
    ), rank=2)
    client = zmq.Context.instance().socket(zmq.DEALER)
    client.setsockopt(zmq.RCVTIMEO, 1000)
    client.connect(f"inproc://replay-{name}")
    try:
        client.send_multipart([b"", b"status-v1"])
        msgs = _recv_until_end(client)
        assert len(msgs) == 1
        assert msgs[0][:2] == [b"", b"status-v1"]
        status = msgspec.msgpack.decode(msgs[0][2])
        assert status == {"epoch": publisher.epoch, "next_sequence": 0, "rank": 2, "blocks": 0}

        client.send_multipart([b"", b"snapshot-v2"])
        chunks = _recv_until_end(client)
        assert len(chunks) == 1
        assert chunks[0][:3] == [b"", b"snapshot-v2", (0).to_bytes(8, "big")]
        snap = msgspec.msgpack.decode(chunks[0][3])
        assert snap == {
            "v": 2,
            "epoch": publisher.epoch,
            "rank": 2,
            "snapshot_id": 1,
            "next_sequence": 0,
            "chunk_index": 0,
            "total_chunks": 1,
            "compression": "none",
            "block_size": 0,
            "blocks": [],
        }
    finally:
        client.close(linger=0)
        publisher.close()


def test_snapshot_v2_chunking_dual_medium_lora_filter_and_compact_tokens() -> None:
    name = uuid.uuid4().hex
    publisher = Publisher(Config(
        enable_kv_cache_events=True,
        endpoint=f"inproc://pub-{name}",
        replay_endpoint=f"inproc://replay-{name}",
        snapshot_v2_chunk_blocks=2,
    ), rank=1)
    client = zmq.Context.instance().socket(zmq.DEALER)
    client.setsockopt(zmq.RCVTIMEO, 1000)
    client.connect(f"inproc://replay-{name}")
    try:
        h1, h2, h3, h_lora = b"\x01" * 32, b"\x02" * 32, b"\x03" * 32, b"\x04" * 32
        # GPU chain of 2 blocks + same h1 on CPU with distinct checkpoint_recoverable + 1 LoRA block (must be filtered)
        publisher.emit({
            "type": "BlockStored",
            "block_hashes": [h1, h2],
            "parent_block_hash": None,
            "token_ids": [10, 20, 30, 40, 50, 60, 70, 80],
            "block_size": 4,
            "medium": "GPU",
            "namespace": "rsinfer-ns",
            "checkpoint_recoverable": True,
            "lora_id": None,
            "lora_name": None,
        }, rank=1)
        publisher.emit({
            "type": "BlockStored",
            "block_hashes": [h1],
            "parent_block_hash": None,
            "token_ids": [10, 20, 30, 40],
            "block_size": 4,
            "medium": "CPU",
            "namespace": "rsinfer-ns",
            "checkpoint_recoverable": False,
            "lora_id": None,
            "lora_name": None,
        }, rank=1)
        publisher.emit({
            "type": "BlockStored",
            "block_hashes": [h3],
            "parent_block_hash": h2,
            "token_ids": [90, 100, 110, 120],
            "block_size": 4,
            "medium": "GPU",
            "namespace": "rsinfer-ns",
            "lora_id": None,
            "lora_name": None,
        }, rank=1)
        publisher.emit({
            "type": "BlockStored",
            "block_hashes": [h_lora],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "medium": "GPU",
            "namespace": "rsinfer-ns",
            "lora_id": 7,
            "lora_name": "adapter-a",
        }, rank=1)
        publisher.flush()
        assert publisher.drain()

        # status-v1 reflects sequence & resident blocks
        client.send_multipart([b"", b"status-v1"])
        st_msgs = _recv_until_end(client)
        status = msgspec.msgpack.decode(st_msgs[0][2])
        assert status["epoch"] == publisher.epoch
        assert status["next_sequence"] == 1
        assert status["rank"] == 1
        assert status["blocks"] == 5

        # First snapshot-v2 (4 non-LoRA blocks => 2 chunks of 2)
        client.send_multipart([b"", b"snapshot-v2"])
        raw_chunks = _recv_until_end(client)
        assert len(raw_chunks) == 2
        decoded = []
        for idx, frame in enumerate(raw_chunks):
            assert frame[:3] == [b"", b"snapshot-v2", (1).to_bytes(8, "big")]
            chunk = msgspec.msgpack.decode(frame[3])
            assert chunk["v"] == 2
            assert chunk["epoch"] == publisher.epoch
            assert chunk["rank"] == 1
            assert chunk["snapshot_id"] == 1
            assert chunk["next_sequence"] == 1
            assert chunk["chunk_index"] == idx
            assert chunk["total_chunks"] == 2
            assert chunk["compression"] == "none"
            assert chunk["block_size"] == 4
            decoded.extend(chunk["blocks"])

        assert len(decoded) == 4
        by_key = {(b[2], b[0]): b for b in decoded}
        assert ("GPU", h_lora) not in by_key
        assert by_key[("GPU", h1)] == [h1, None, "GPU", "rsinfer-ns", True, by_key[("GPU", h1)][5]]
        assert _unpack_i32_le(by_key[("GPU", h1)][5]) == [10, 20, 30, 40]
        assert by_key[("CPU", h1)][4] is False
        assert _unpack_i32_le(by_key[("CPU", h1)][5]) == [10, 20, 30, 40]
        assert by_key[("GPU", h2)][1] == h1
        assert _unpack_i32_le(by_key[("GPU", h2)][5]) == [50, 60, 70, 80]
        assert by_key[("GPU", h3)][1] == h2
        assert by_key[("GPU", h3)][4] is None
        assert _unpack_i32_le(by_key[("GPU", h3)][5]) == [90, 100, 110, 120]

        # Second snapshot-v2 strictly increments snapshot_id
        client.send_multipart([b"", b"snapshot-v2"])
        second = _recv_until_end(client)
        assert msgspec.msgpack.decode(second[0][3])["snapshot_id"] == 2
    finally:
        client.close(linger=0)
        publisher.close()


def test_snapshot_v2_incomplete_chunk_and_concurrent_eviction_catchup() -> None:
    """Lando's two boundary cases: dropped chunk prevents switch; eviction during snapshot is caught up via replay."""
    name = uuid.uuid4().hex
    publisher = Publisher(Config(
        enable_kv_cache_events=True,
        endpoint=f"inproc://pub-{name}",
        replay_endpoint=f"inproc://replay-{name}",
        snapshot_v2_chunk_blocks=1,
    ))
    client = zmq.Context.instance().socket(zmq.DEALER)
    client.setsockopt(zmq.RCVTIMEO, 1000)
    client.connect(f"inproc://replay-{name}")
    try:
        h1, h2, h3 = b"\x11" * 32, b"\x22" * 32, b"\x33" * 32
        publisher.publish([{
            "type": "BlockStored",
            "block_hashes": [h1, h2, h3],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3, 4, 5, 6],
            "block_size": 2,
            "medium": "GPU",
            "namespace": "ns",
        }], 1.0)
        assert publisher.drain()

        # Pull 3 chunks, intentionally drop chunk 1 -> consumer must reject incomplete assembly.
        client.send_multipart([b"", b"snapshot-v2"])
        chunks = [msgspec.msgpack.decode(f[3]) for f in _recv_until_end(client)]
        assert len(chunks) == 3
        incomplete = [c for c in chunks if c["chunk_index"] != 1]
        active_index: dict[tuple[str, bytes], list[int]] = {}
        seen_indices = {c["chunk_index"] for c in incomplete}
        if seen_indices == set(range(incomplete[0]["total_chunks"])):
            for c in incomplete:
                for blk in c["blocks"]:
                    active_index[(blk[2], blk[0])] = _unpack_i32_le(blk[5])
        assert not active_index

        # Now evict h3 right after snapshot-v2 is taken (simulating eviction in flight),
        # then assemble complete snapshot-v2 and replay from next_sequence -> h3 must be gone.
        client.send_multipart([b"", b"snapshot-v2"])
        snap_chunks = [msgspec.msgpack.decode(f[3]) for f in _recv_until_end(client)]
        assert len(snap_chunks) == 3
        snap_next_seq = snap_chunks[0]["next_sequence"]
        publisher.publish([{"type": "BlockRemoved", "block_hashes": [h3], "medium": "GPU"}], 2.0)
        assert publisher.drain()

        rebuilt: dict[tuple[str, bytes], list[int]] = {}
        assert {c["chunk_index"] for c in snap_chunks} == set(range(snap_chunks[0]["total_chunks"]))
        for c in snap_chunks:
            for blk in c["blocks"]:
                rebuilt[(blk[2], blk[0])] = _unpack_i32_le(blk[5])
        assert ("GPU", h3) in rebuilt

        # Catch up via incremental replay starting at snapshot's next_sequence
        client.send_multipart([b"", snap_next_seq.to_bytes(8, "big")])
        replay_msgs = _recv_until_end(client)
        assert len(replay_msgs) == 1
        _ts, events, _rank = msgspec.msgpack.decode(replay_msgs[0][3])
        for ev in events:
            if ev["type"] == "BlockRemoved":
                for bh in ev["block_hashes"]:
                    rebuilt.pop((ev["medium"], bh), None)
        assert ("GPU", h3) not in rebuilt
        assert set(rebuilt) == {("GPU", h1), ("GPU", h2)}
    finally:
        client.close(linger=0)
        publisher.close()


def test_snapshot_v2_default_chunk_bound_stays_under_4mib() -> None:
    """Default 3,072 blocks * 256 tokens per chunk stays strictly under 4 MiB per ZMQ frame."""
    name = uuid.uuid4().hex
    publisher = Publisher(Config(
        enable_kv_cache_events=True,
        endpoint=f"inproc://pub-{name}",
        replay_endpoint=f"inproc://replay-{name}",
    ))
    client = zmq.Context.instance().socket(zmq.DEALER)
    client.setsockopt(zmq.RCVTIMEO, 5000)
    client.connect(f"inproc://replay-{name}")
    try:
        tokens = list(range(100000, 100256))
        events = [{
            "type": "BlockStored",
            "block_hashes": [i.to_bytes(32, "big")],
            "parent_block_hash": (i - 1).to_bytes(32, "big") if i > 0 else None,
            "token_ids": tokens,
            "block_size": 256,
            "medium": "CPU",
            "namespace": "rsinfer-ns",
            "checkpoint_recoverable": True,
        } for i in range(3073)]
        publisher.publish(events, 1.0)
        assert publisher.drain()
        client.send_multipart([b"", b"snapshot-v2"])
        raw_chunks = _recv_until_end(client)
        assert len(raw_chunks) == 2
        assert max(len(frame[3]) for frame in raw_chunks) < 4 * 1024 * 1024
        c0 = msgspec.msgpack.decode(raw_chunks[0][3])
        c1 = msgspec.msgpack.decode(raw_chunks[1][3])
        assert c0["total_chunks"] == 2 and c0["chunk_index"] == 0 and len(c0["blocks"]) == 3072
        assert c1["total_chunks"] == 2 and c1["chunk_index"] == 1 and len(c1["blocks"]) == 1
    finally:
        client.close(linger=0)
        publisher.close()


def test_snapshot_v2_preserves_per_dp_rank_isolation() -> None:
    """Under DP>1, snapshot-v2 emits separate chunks tagged with each domain's own rank."""
    name = uuid.uuid4().hex
    publisher = Publisher(Config(
        enable_kv_cache_events=True,
        endpoint=f"inproc://pub-{name}",
        replay_endpoint=f"inproc://replay-{name}",
    ))
    client = zmq.Context.instance().socket(zmq.DEALER)
    client.setsockopt(zmq.RCVTIMEO, 2000)
    client.connect(f"inproc://replay-{name}")
    try:
        h0, h1 = b"\x11" * 32, b"\x22" * 32
        publisher.emit({
            "type": "BlockStored",
            "block_hashes": [h0],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
            "medium": "GPU",
            "namespace": "ns",
            "checkpoint_recoverable": True,
        }, rank=0)
        publisher.emit({
            "type": "BlockStored",
            "block_hashes": [h1],
            "parent_block_hash": None,
            "token_ids": [5, 6, 7, 8],
            "block_size": 4,
            "medium": "GPU",
            "namespace": "ns",
            "checkpoint_recoverable": True,
        }, rank=1)
        publisher.flush()
        assert publisher.drain()
        client.send_multipart([b"", b"snapshot-v2"])
        raw_chunks = _recv_until_end(client)
        assert len(raw_chunks) == 2
        decoded = [msgspec.msgpack.decode(frame[3]) for frame in raw_chunks]
        by_rank = {c["rank"]: [b[0] for b in c["blocks"]] for c in decoded}
        assert by_rank == {0: [h0], 1: [h1]}
        assert [c["chunk_index"] for c in decoded] == [0, 1]
        assert all(c["total_chunks"] == 2 for c in decoded)
    finally:
        client.close(linger=0)
        publisher.close()


def test_snapshot_v2_backpressure_slow_reader_receives_all_5000_chunks_and_end_marker() -> None:
    """With 5,000 single-block chunks (>4096 default ROUTER SNDHWM) and a 250 ms reader pause,
    ROUTER_MANDATORY + bounded retry must deliver every chunk and the -1 end marker intact."""
    name = uuid.uuid4().hex
    publisher = Publisher(Config(
        enable_kv_cache_events=True,
        endpoint=f"inproc://pub-{name}",
        replay_endpoint=f"inproc://replay-{name}",
        buffer_steps=16,  # forces ROUTER SNDHWM to floor 4096 (< 5000 chunks!)
        snapshot_v2_chunk_blocks=1,
    ))
    client = zmq.Context.instance().socket(zmq.DEALER)
    client.setsockopt(zmq.RCVTIMEO, 5000)
    client.setsockopt(zmq.RCVHWM, 64)
    client.connect(f"inproc://replay-{name}")
    try:
        total = 5000
        events = [{
            "type": "BlockStored",
            "block_hashes": [i.to_bytes(32, "big")],
            "parent_block_hash": None,
            "token_ids": [i, i + 1],
            "block_size": 2,
            "medium": "GPU",
            "namespace": "ns",
            "checkpoint_recoverable": True,
        } for i in range(total)]
        publisher.publish(events, 1.0)
        assert publisher.drain()
        client.send_multipart([b"", b"snapshot-v2"])
        time.sleep(0.25)  # Pause reader 250ms so ROUTER hits SNDHWM backpressure
        raw_chunks = _recv_until_end(client)
        assert len(raw_chunks) == total
        indices = [msgspec.msgpack.decode(frame[3])["chunk_index"] for frame in raw_chunks]
        assert indices == list(range(total))
    finally:
        client.close(linger=0)
        publisher.close()
