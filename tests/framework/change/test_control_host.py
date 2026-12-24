"""Focused regressions for core.control.host: the snapshot publish race and the config rollback.

``materialize`` is reached for the same file list by concurrent snapshots (a change's candidate and
an analysis of it); losing the publish race must not fail the caller. ``ControlParticipant._undo``
stages the old config values back while the new units are still loaded; a failed stage must be
reported so abort requires recovery, not silently leave the new values in place.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from core.change.blobs import BlobStore
from core.change.types import ProcActions
from core.common.ids import HostId, ProcId, UnitId
from core.common.manifest import ConfigKeyDecl
from core.common.result import Ok
from core.control.host import ControlParticipant, ControlPlane, _Local, materialize
from unit.runtime import UnitRuntime


def test_materialize_tolerates_a_concurrent_snapshot_of_the_same_files(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    files = {"engine/toyc/a.py": blobs.put(b"X = 1\n"), "engine/toyc/b.py": blobs.put(b"Y = 2\n")}
    root = tmp_path / "snapshots"

    # Both callers pass the `target.is_dir()` check and build a tmp tree before either publishes.
    barrier = threading.Barrier(2, timeout=10)
    real_rename = os.rename

    def racing_rename(src: Path, dst: Path) -> None:
        barrier.wait()
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", racing_rename)
    results: list[Path] = []
    errors: list[BaseException] = []

    def call() -> None:
        try:
            results.append(materialize(blobs, files, root))
        except BaseException as e:  # noqa: BLE001 - the loser of the race must not raise
            errors.append(e)

    threads = [threading.Thread(target=call) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors, errors
    assert len(results) == 2 and results[0] == results[1]
    engine = results[0]
    assert (engine / "toyc" / "a.py").read_bytes() == b"X = 1\n"
    assert (engine / "toyc" / "b.py").read_bytes() == b"Y = 2\n"
    assert not list(root.glob(".tmp-*"))


def test_materialize_still_fails_and_cleans_up_when_rename_cannot_publish(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    files = {"engine/toyc/a.py": blobs.put(b"X = 1\n")}
    root = tmp_path / "snapshots"

    def broken_rename(src: Path, dst: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "rename", broken_rename)
    with pytest.raises(OSError, match="disk full"):
        materialize(blobs, files, root)
    assert not list(root.glob(".tmp-*"))
    assert not list(root.iterdir())  # nothing published, the half-built tree removed


def _runtime_with_a_key() -> UnitRuntime:
    rt = UnitRuntime(ProcId(HostId("host-a"), "control", 0))
    decl = ConfigKeyDecl(type="str", default="old", binding="live")
    assert isinstance(rt.config.declare("toyc.k", UnitId("toyc.owner"), decl, "old"), Ok)
    assert isinstance(rt.config.apply({"toyc.k": "new"}), Ok)  # the change took the new value
    return rt


def _local(rt: UnitRuntime) -> _Local:
    c = _Local(1, ProcActions(rt.proc), "", {}, {"toyc.k": "new"})
    c.old_config = {"toyc.k": "old"}
    return c  # reverse is None: only the config rollback runs here


def test_undo_reports_when_the_old_config_cannot_be_staged_back() -> None:
    rt = _runtime_with_a_key()
    part = ControlParticipant(cast(ControlPlane, SimpleNamespace(runtime=rt)))
    c = _local(rt)
    rt.config.retract_owner(UnitId("toyc.owner"))  # the unit owning the key is gone

    errors = part._undo(c)
    assert any(d.code == "config.undeclared" for d in errors)
    assert any(d.code == "control.rollback_failed" for d in errors)
    assert all(d.severity == "error" for d in errors)
    assert c.old_config == {}  # cleared so a subsequent abort() does not double-report rollback errors


def test_abort_reports_a_failed_config_rollback() -> None:
    rt = _runtime_with_a_key()
    part = ControlParticipant(cast(ControlPlane, SimpleNamespace(runtime=rt)))
    c = _local(rt)
    part.change = c
    rt.config.retract_owner(UnitId("toyc.owner"))

    errors = part.abort(1)
    assert any(d.code == "control.rollback_failed" for d in errors)
    assert all(d.severity == "error" for d in errors)  # the coordinator requires recovery
    assert part.change is None


def test_abort_after_failed_undo_does_not_double_report_config_rollback() -> None:
    rt = _runtime_with_a_key()
    part = ControlParticipant(cast(ControlPlane, SimpleNamespace(runtime=rt)))
    c = _local(rt)
    part.change = c
    rt.config.retract_owner(UnitId("toyc.owner"))

    c.undo_errors = part._undo(c)
    errors = part.abort(1)
    assert [d.code for d in errors].count("control.rollback_failed") == 1
    assert [d.code for d in errors].count("config.undeclared") == 1
    assert part.change is None


def test_undo_stages_the_old_config_back_when_it_can() -> None:
    rt = _runtime_with_a_key()
    part = ControlParticipant(cast(ControlPlane, SimpleNamespace(runtime=rt)))
    c = _local(rt)

    assert part._undo(c) == []
    assert c.old_config == {}
    assert rt.config.value("toyc.k") == "old"  # committed back, not left at the new value
