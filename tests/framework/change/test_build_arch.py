"""The build step's target architecture comes from the platform's device report (change.md §4.6).
A CUDA device that reports no usable ``sm_`` capability fails the change with that diagnostic;
before, ``next()`` without a default raised ``StopIteration`` inside the build iterator, which
PEP 479 turned into an opaque ``RuntimeError`` (and a bare ``sm_`` entry an ``IndexError``)."""

from __future__ import annotations

import time
from pathlib import Path

import msgspec
import pytest

from core.change.protocol import Prepare
from core.change.types import ProcActions
from core.common.ids import Identity
from core.common.result import Failed, Ok, Result
from core.supervisor.protocol import ProcSpec
from platforms.base import DeviceInfo
from platforms.fake import FakePlatform
from tests.framework.change.harness import Capture
from tests.framework.support import PROC, spec, write_tree
from unit.runtime import ProcessPlan, ReloadPlan
from unit.runtime.host import ProcessHost

REPO = Path(__file__).resolve().parents[3]


class _FirstReply(Capture):
    """As the real ``Deferred``: the first reply wins; ``_rollback`` re-resolves the prepare reply."""

    def resolve(self, result: Result[msgspec.Struct]) -> None:
        if self.result is None:
            super().resolve(result)


BUILT = spec("toyc.built", "toyc.built:Built", process=["worker"], build="toyc.builder:make")

UNIT = """
class Built:
    def __init__(self, ctx, config):
        pass
"""

BUILDER = """
import os


def make():
    with open(os.environ["TOYC_ARCH_LOG"], "a") as f:
        f.write(",".join(os.environ.get(k, "") for k in
                         ("RSINFER_BUILD_SM", "RSINFER_BUILD_SMS", "TORCH_CUDA_ARCH_LIST",
                          "PYTORCH_ROCM_ARCH", "HIP_VISIBLE_DEVICES")) + "\\n")
"""


class _Reporting(FakePlatform):
    """The fake platform, reporting the capabilities under test."""

    def __init__(self, capabilities: list[str]) -> None:
        super().__init__()
        self._reported = DeviceInfo(0, "stub", 1 << 30, capabilities, 8)

    def devices(self) -> list[DeviceInfo]:
        return [self._reported]


@pytest.fixture(autouse=True)
def _no_outer_arch(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("RSINFER_BUILD_SM", "RSINFER_BUILD_SMS", "TORCH_CUDA_ARCH_LIST",
                "PYTORCH_ROCM_ARCH", "HIP_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)


def _host(tmp_path: Path, capabilities: list[str], monkeypatch: pytest.MonkeyPatch) -> ProcessHost:
    v1 = write_tree(tmp_path / "snaps" / "v1" / "engine", {"toyc/built.py": UNIT})
    v2 = write_tree(tmp_path / "snaps" / "v2" / "engine", {"toyc/built.py": UNIT, "toyc/builder.py": BUILDER})
    (v2 / "core").symlink_to(REPO / "engine" / "core")  # the step runs ``python -m core.change.build``
    plan = ProcessPlan(PROC, Identity("v1"), [BUILT], code_root=str(v1))
    host = ProcessHost(ProcSpec(PROC, Identity("v1"), plan, "unused", "127.0.0.1"))
    monkeypatch.setattr(host.rpc, "defer", _FirstReply)
    host.runtime.load_process_plan(plan).unwrap()
    host.runtime.platform = _Reporting(capabilities)
    return host


def _prepare(host: ProcessHost) -> Result[msgspec.Struct]:
    actions = ProcActions(PROC, reload=ReloadPlan(changed_modules=["toyc.built"], units_to_reload=[BUILT]))
    msg = Prepare(1, Identity("v2"), actions, 30)
    result = host.handlers[type(msg)](host.registry.wrap(msg, host.me), msg)
    assert isinstance(result, _FirstReply)
    deadline = time.monotonic() + 10
    while result.result is None and time.monotonic() < deadline:
        host.participant.tick()
        time.sleep(0.02)
    assert result.result is not None, "no reply within the safe points"
    return result.result


@pytest.mark.parametrize("capabilities", [["cuda"], ["cuda", "sm_"], ["cuda", "sm_9"], ["cuda", "sm_90a"],
                                            ["cuda", "gfx"], ["cuda", "gfx90a;gfx942"]])
def test_a_cuda_device_without_an_sm_report_fails_the_change_with_that_diagnostic(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capabilities: list[str]) -> None:
    log = tmp_path / "arch.log"
    monkeypatch.setenv("TOYC_ARCH_LOG", str(log))
    host = _host(tmp_path, capabilities, monkeypatch)
    try:
        r = _prepare(host)
        assert isinstance(r, Failed), r
        reasons = [d.reason for d in r.diagnostics]
        assert any("no sm_ architecture reported for CUDA device" in reason for reason in reasons), reasons
        assert not any("StopIteration" in reason or "IndexError" in reason for reason in reasons), reasons
        assert any(d.code == "change.build_failed" for d in r.diagnostics), r.diagnostics
        assert not log.exists()  # no builder was launched
        assert host.participant.change is None and not host.paused  # rolled back, serving again
    finally:
        host.shutdown()


def test_a_reported_sm_reaches_the_builders_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "arch.log"
    monkeypatch.setenv("TOYC_ARCH_LOG", str(log))
    host = _host(tmp_path, ["cuda", "sm_90"], monkeypatch)
    try:
        assert host._device_arch() == "cuda:90:8"
        r = _prepare(host)
        assert isinstance(r, Ok), r
        assert log.read_text().splitlines() == ["90,8,9.0,,"]
    finally:
        host.shutdown()


@pytest.mark.covers(edges=("ctrl",), ladder=(5,), kinds=("framework",))
@pytest.mark.parametrize("target", ["gfx1151", "gfx90a"])
def test_a_gfx_build_uses_the_checked_in_target_and_no_sm(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    log = tmp_path / "arch.log"
    monkeypatch.setenv("TOYC_ARCH_LOG", str(log))
    monkeypatch.setenv("RSINFER_BUILD_SM", "90")
    monkeypatch.setenv("RSINFER_BUILD_SMS", "100")
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "9.0")
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx942")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    host = _host(tmp_path, ["cuda", target, "cuda_graph"], monkeypatch)
    try:
        assert host._device_arch() == f"rocm:{target}:8"
        result = _prepare(host)
        assert isinstance(result, Ok), result
        assert log.read_text().splitlines() == [f",,,{target},"]
    finally:
        host.shutdown()


def test_a_device_without_cuda_builds_without_arch_variables(tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "arch.log"
    monkeypatch.setenv("TOYC_ARCH_LOG", str(log))
    host = _host(tmp_path, ["vmm", "graph"], monkeypatch)
    try:
        r = _prepare(host)
        assert isinstance(r, Ok), r
        assert log.read_text().splitlines() == [",,,,"]
    finally:
        host.shutdown()
