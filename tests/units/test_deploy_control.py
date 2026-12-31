"""``deploy/rsinfer.py`` fails fast when ``control`` / ``sleep`` / ``wake`` targets a stopped engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NoReturn

import pytest

import core.control.client as control_client
import deploy.rsinfer as rsinfer


def _write_control_json(run: Path, address: str = "tcp://127.0.0.1:39147") -> None:
    ctrl_dir = run / "control"
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    (ctrl_dir / "control.json").write_text(json.dumps({"control": address}), encoding="utf-8")


def test_control_address_missing_control_json(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no control/control.json"):
        rsinfer.control_address(tmp_path)


def test_control_address_fails_fast_on_stale_control_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_control_json(tmp_path)

    def _no_procs(_run: Path) -> tuple[int | None, list[int]]:
        return (None, [])

    monkeypatch.setattr(rsinfer, "engine_processes", _no_procs)
    with pytest.raises(SystemExit, match="no engine is running here"):
        rsinfer.control_address(tmp_path)


def test_control_address_reports_orphaned_processes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_control_json(tmp_path)

    def _orphans(_run: Path) -> tuple[int | None, list[int]]:
        return (None, [12345, 12346])

    monkeypatch.setattr(rsinfer, "engine_processes", _orphans)
    with pytest.raises(SystemExit, match="orphaned processes"):
        rsinfer.control_address(tmp_path)


def test_control_address_returns_endpoint_when_control_plane_is_alive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_control_json(tmp_path, "tcp://127.0.0.1:39147")

    def _alive(_run: Path) -> tuple[int | None, list[int]]:
        return (4242, [4242, 4243])

    monkeypatch.setattr(rsinfer, "engine_processes", _alive)
    assert rsinfer.control_address(tmp_path) == "tcp://127.0.0.1:39147"


def test_explicit_control_bypasses_local_run_liveness_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _unexpected(_run: Path) -> NoReturn:
        raise AssertionError("engine_processes should not be called when --control is explicit")

    monkeypatch.setattr(rsinfer, "engine_processes", _unexpected)
    args = argparse.Namespace(control="tcp://10.0.0.5:9000", run=tmp_path)
    assert rsinfer.control_argv(args) == ["--control", "tcp://10.0.0.5:9000"]


def test_cmd_control_and_sleep_fail_fast_without_invoking_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_control_json(tmp_path)

    def _no_procs(_run: Path) -> tuple[int | None, list[int]]:
        return (None, [])

    def _unexpected_client(_argv: list[str]) -> NoReturn:
        raise AssertionError("control client should not be invoked for a stopped engine")

    def _unexpected_topology(_run: Path, _rest: list[str]) -> NoReturn:
        raise AssertionError("changed_topology should not be called for a stopped engine")

    monkeypatch.setattr(rsinfer, "engine_processes", _no_procs)
    monkeypatch.setattr(control_client, "main", _unexpected_client)
    monkeypatch.setattr(rsinfer, "changed_topology", _unexpected_topology)

    ctrl_args = argparse.Namespace(control=None, run=tmp_path, rest=["apply", "--source", str(tmp_path)])
    with pytest.raises(SystemExit, match="no engine is running here"):
        rsinfer.cmd_control(ctrl_args)

    sleep_args = argparse.Namespace(control=None, run=tmp_path, force=False, wait_empty=None)
    with pytest.raises(SystemExit, match="no engine is running here"):
        rsinfer.cmd_sleep(sleep_args, asleep=True)
    with pytest.raises(SystemExit, match="no engine is running here"):
        rsinfer.cmd_sleep(sleep_args, asleep=False)
