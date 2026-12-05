"""A stand-in for Mooncake's Transfer Engine, ``mooncake.engine.TransferEngine``: the calls ``pd.py``
makes, between engines of this process (each one a session ``host:port``): one-sided reads of a peer's
memory by address, as the real one reads registered memory. A read outside the memory the two ends
registered fails, as the real one refuses it. ``install`` puts it where ``pd.py`` imports it from."""

from __future__ import annotations

import ctypes
import itertools
import sys
import types
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakeFabric:
    engines: dict[str, FakeTransferEngine] = field(default_factory=dict[str, "FakeTransferEngine"])
    reads: list[tuple[str, int]] = field(default_factory=list[tuple[str, int]])
    """(session read from, bytes) per read."""
    fail_reads: int = 0


_fabric = [FakeFabric()]
_ports = itertools.count(17000)


def fabric() -> FakeFabric:
    return _fabric[0]


class FakeTransferEngine:
    def __init__(self) -> None:
        self.session = ""
        self.registered: dict[int, int] = {}

    def initialize(self, host: str, metadata: str, protocol: str, device: str) -> int:
        self.port = next(_ports)
        self.session = f"{host}:{self.port}"
        fabric().engines[self.session] = self
        return 0

    def get_rpc_port(self) -> int:
        return self.port

    def batch_register_memory(self, ptrs: list[int], lengths: list[int]) -> int:
        self.registered.update(zip(ptrs, lengths, strict=True))
        return 0

    def batch_unregister_memory(self, ptrs: list[int]) -> int:
        for p in ptrs:
            self.registered.pop(p, None)
        return 0

    def _inside(self, ptr: int, n: int) -> bool:
        return any(base <= ptr and ptr + n <= base + size for base, size in self.registered.items())

    def batch_transfer_sync_read(self, session: str, buffers: list[int], peer_buffer_addresses: list[int],
                                 lengths: list[int]) -> int:
        """One-sided: the peer's memory at ``peer_buffer_addresses`` into this engine's at ``buffers``."""
        target = fabric().engines.get(session)
        if target is None or fabric().fail_reads:
            fabric().fail_reads = max(0, fabric().fail_reads - 1)
            return -1
        if not all(self._inside(b, n) and target._inside(p, n)
                   for b, p, n in zip(buffers, peer_buffer_addresses, lengths, strict=True)):
            return -1
        for b, p, n in zip(buffers, peer_buffer_addresses, lengths, strict=True):
            ctypes.memmove(b, p, n)
            fabric().reads.append((session, n))
        return 0


def install(monkeypatch: Any) -> FakeFabric:
    """A fresh fabric, importable as ``mooncake.engine`` for this test."""
    _fabric[0] = FakeFabric()
    package = types.ModuleType("mooncake")
    engine = types.ModuleType("mooncake.engine")
    setattr(engine, "TransferEngine", FakeTransferEngine)
    setattr(package, "engine", engine)
    monkeypatch.setitem(sys.modules, "mooncake", package)
    monkeypatch.setitem(sys.modules, "mooncake.engine", engine)
    return _fabric[0]
