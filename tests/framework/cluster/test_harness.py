"""The harness's own bookkeeping: ``start_agent`` hands the agent's stdout to a file it opens, and
must not keep that file open in the test process."""

from __future__ import annotations

import asyncio
import gc
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import IO, cast

import pytest

from core.change.blobs import BlobStore
from core.supervisor import Supervisor
from tests.framework.cluster.harness import Cluster, cluster


def cluster_without_agents(tmp_path: Path) -> Cluster:
    """A cluster whose supervisor no agent ever reaches: ``start_agent`` only asks it for its address."""
    return Cluster(tmp_path, cast(Supervisor, SimpleNamespace(address="tcp://127.0.0.1:1")),
                   BlobStore(tmp_path / "blobs"))


def test_start_agent_closes_the_log_file_it_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The handle goes into the child as a duplicated descriptor; the parent keeps nothing."""
    opened: list[IO[bytes]] = []

    async def spawn(*args: object, **kwargs: object) -> object:
        opened.append(cast(IO[bytes], kwargs["stdout"]))
        return object()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)

    async def main() -> None:
        c = cluster_without_agents(tmp_path)
        await c.start_agent("host-a")

    asyncio.run(main())
    assert (tmp_path / "agent-host-a.log").exists()
    assert len(opened) == 1
    assert opened[0].closed


def test_start_agent_closes_the_log_file_when_the_spawn_fails(tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[IO[bytes]] = []

    async def spawn(*args: object, **kwargs: object) -> object:
        opened.append(cast(IO[bytes], kwargs["stdout"]))
        raise OSError("no process for you")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)

    async def main() -> None:
        c = cluster_without_agents(tmp_path)
        with pytest.raises(OSError):
            await c.start_agent("host-a")

    asyncio.run(main())
    assert len(opened) == 1
    assert opened[0].closed


def test_the_agent_still_logs_after_the_harness_closed_its_handle(tmp_path: Path) -> None:
    """A real agent: its output reaches the log, and no unclosed file is left behind in the test."""
    async def main() -> None:
        async with cluster(tmp_path, ["host-a"]) as c:
            log = tmp_path / "agent-host-c.log"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                # refused on registration, so it says why and exits 2
                agent = await c.start_agent("host-c", platform={"name": "fake", "versions": {"driver": "1"}})
                gc.collect()
                assert await asyncio.wait_for(agent.process.wait(), 20) == 2
            assert "registration refused" in log.read_text()
            assert [w for w in caught if issubclass(w.category, ResourceWarning) and str(log) in str(w.message)] == []

    asyncio.run(main())
