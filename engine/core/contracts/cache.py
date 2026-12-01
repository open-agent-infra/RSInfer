"""Scheduler/worker handoff for host-cache transfers and canonical block hashing.

An expired client deadline is not cancellation. Item ownership stays with the
transfer until all participating workers acknowledge or their content version is
authoritatively retired.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from typing import Literal

import msgspec

MAX_CONTROL_BYTES = 16 * 1024 * 1024


def block_chain_hashes(
    namespace: str,
    tokens: Sequence[int],
    block_size: int,
    *,
    parent: bytes | None = None,
) -> tuple[bytes, ...]:
    """Compute deterministic parent-chained 32-byte block hashes for aligned tokens.

    Each block hash commits to ``(namespace, parent_hash, block_tokens)`` so shared
    prefixes produce identical block hashes across checkpoints and instances while
    isolating incompatible namespaces.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if len(tokens) % block_size != 0:
        raise ValueError(f"token count {len(tokens)} must be a multiple of block_size {block_size}")
    hashes: list[bytes] = []
    for offset in range(0, len(tokens), block_size):
        chunk = [int(t) for t in tokens[offset:offset + block_size]]
        parent = hashlib.sha256(msgspec.msgpack.encode([namespace, parent, chunk])).digest()
        hashes.append(parent)
    return tuple(hashes)


class Command(msgspec.Struct, frozen=True):
    identity: str
    operation: Literal[
        "backup", "restore", "contains", "remove", "clear", "probe_remote", "fetch_restore", "status"
    ]
    key: str = ""
    items: dict[str, list[int]] = {}
    after_sequence: int = -1
    request_id: int = 0
    keys: tuple[str, ...] = ()
    block_hashes: tuple[str, ...] = ()
    kv_offset: int = 0


class Reply(msgspec.Struct, frozen=True):
    identity: str
    ok: bool
    changes: list[tuple[int, str, str]]
    oldest_sequence: int
    next_sequence: int
    error: str = ""
    request_id: int = 0
    available: dict[str, str] = {}
