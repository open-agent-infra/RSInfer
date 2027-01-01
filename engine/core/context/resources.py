"""Resource leases handed to units as revocable registrations (context.md §5).

Streams are named by purpose (``"alt"``, ``"offload"``); one stream per
(purpose, device), shared by every unit that leases that purpose. Buffers are
private to the leasing instance. Leases return to the pool when the unit unloads.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Hashable, Set as AbstractSet
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from core.common.ids import InstanceId
from platforms.base import Platform, Stream


@dataclass
class _StreamLease:
    stream: Stream
    holders: set[InstanceId] = field(default_factory=set[InstanceId])


class ResourceKind(IntEnum):
    BACKING = 0
    HANDLE = 1
    DESCRIPTOR = 2
    GRAPH = 3


@dataclass
class _Lease:
    value: Any
    close: Callable[[], None]
    owner: InstanceId | None
    kind: ResourceKind
    private: bool = False


_active = ContextVar["Resources | None"]("active_resources", default=None)


def native_handle[T](key: str, load: Callable[[], T]) -> T:
    """Native code can outlive Python modules. Keep one handle per build key for the process."""
    table = _active.get()
    if table is None:  # isolated compiler
        return load()
    if key not in table.native:
        if len(table.native) >= table.native_limit:
            raise RuntimeError("native library budget reached: restart the process")
        table.native[key] = load()
    return table.native[key]


class Resources:
    def __init__(self, platform: Platform | None) -> None:
        self._platform = platform
        self._streams: dict[tuple[str, int], _StreamLease] = {}
        self._buffers: dict[tuple[InstanceId, str], Any] = {}
        self._leases: dict[tuple[str, str, Hashable], _Lease] = {}
        self.pending: int | None = None
        self._failed: Exception | None = None
        self.native: dict[str, Any] = {}
        self.native_limit = 256

    @contextmanager
    def bind(self) -> Generator[None]:
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    def begin(self, transaction: int) -> None:
        if self.pending is not None:
            raise RuntimeError(f"resource transaction {self.pending} still open")
        self.pending = transaction

    @property
    def failed(self) -> bool:
        return self._failed is not None

    def _close_retired(self, retired: list[tuple[tuple[str, str, Hashable], _Lease]], *, sync: bool = False) -> None:
        if self._failed is not None:
            raise self._failed
        try:
            if sync and self._platform is not None:
                for dev in self._platform.devices():
                    self._platform.synchronize(dev.index)
            for key, lease in sorted(retired, key=lambda item: item[1].kind, reverse=True):
                lease.close()  # stop on deregistration failure: keep the backing and fence this host
                del self._leases[key]
        except Exception as exc:
            self._failed = exc
            raise

    def release_retired(self, *, staged: AbstractSet[str] = frozenset()) -> bool:
        """Release unowned generation-private leases once private backing can be reclaimed."""
        if self._failed is not None:
            raise self._failed
        max_blocking = max(
            (v.kind for v in self._leases.values()
             if (v.owner is None and not v.private) or (v.owner is not None and v.owner.unit in staged)),
            default=-1,
        )
        releasable = [(k, v) for k, v in reversed(self._leases.items())
                      if v.owner is None and v.private and v.kind >= max_blocking]
        if not any(v.kind is ResourceKind.BACKING for _, v in releasable):
            return False
        self._close_retired(releasable, sync=True)
        return True

    def finish(self, transaction: int) -> None:
        """After commit or reverse reload, only the winning instances still hold claims."""
        if transaction != self.pending:
            raise RuntimeError(f"expected resource transaction {self.pending}, got {transaction}")
        self._close_retired([(k, v) for k, v in reversed(self._leases.items()) if v.owner is None])
        self.pending = None

    def retain[T](self, owner: InstanceId, name: str, layout: Hashable, factory: Callable[[], T],
                  close: Callable[[T], None], kind: ResourceKind, *, private: bool = False
                  ) -> tuple[T, Callable[[], None] | None]:
        key = (owner.unit, name, layout)
        lease = self._leases.get(key)
        if lease is None:
            value = factory()
            lease = self._leases[key] = _Lease(value, lambda: close(value), owner, kind, private)
        elif lease.owner == owner and lease.kind == kind:
            return lease.value, None
        elif lease.owner is not None or lease.kind != kind:
            raise RuntimeError(f"{owner}: incompatible live lease {key}")
        else:
            lease.owner = owner

        def release() -> None:
            if lease.owner != owner:
                return
            lease.owner = None
            if self.pending is None:
                lease.close()
                del self._leases[key]

        return lease.value, release

    def retire(self, owner: InstanceId, name: str, close: Callable[[], None],
               kind: ResourceKind) -> Callable[[], None]:
        _, release = self.retain(owner, name, object(), lambda: close, lambda fn: fn(), kind, private=True)
        assert release is not None
        return release

    def lease_stream(self, owner: InstanceId, name: str, device: int = 0) -> tuple[Stream, Callable[[], None]]:
        if self._platform is None:
            raise RuntimeError("this process has no platform; streams are unavailable")
        lease = self._streams.get((name, device))
        if lease is None:
            lease = self._streams[(name, device)] = _StreamLease(self._platform.stream(device))
        if owner in lease.holders:
            raise RuntimeError(f"{owner} already leases stream {name!r} on device {device}")
        lease.holders.add(owner)

        def release() -> None:
            current = self._streams.get((name, device))
            if current is None:
                return
            current.holders.discard(owner)
            if not current.holders:
                del self._streams[(name, device)]

        return lease.stream, release

    def lease_buffer[T](self, owner: InstanceId, name: str, factory: Callable[[], T]) -> tuple[T, Callable[[], None]]:
        key = (owner, name)
        if key in self._buffers:
            raise RuntimeError(f"{owner} already leases buffer {name!r}")
        buf = self._buffers[key] = factory()

        def release() -> None:
            self._buffers.pop(key, None)

        return buf, release

    def held_by(self, owner: InstanceId) -> list[str]:
        out = [f"stream:{n}@{d}" for (n, d), lease in self._streams.items() if owner in lease.holders]
        out += [f"buffer:{n}" for (o, n) in self._buffers if o == owner]
        out += [f"lease:{k[1]}" for k, lease in self._leases.items() if lease.owner == owner]
        return sorted(out)
