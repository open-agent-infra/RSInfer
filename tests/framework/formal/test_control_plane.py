"""A local 2PC participant reloads the four services used to drive its own transaction."""
from __future__ import annotations

import asyncio
from pathlib import Path

import msgspec
import pytest

from core.change.protocol import Abort, Commit
from core.change.types import ChangeSet, ProcActions
from core.common.ids import ProcId
from core.common.result import Result
from core.control.host import CONTROL_SERVICES, ControlPlane
from tests.framework.change.harness import Harness, OLD, harness as harness
from tests.framework.formal.replay import trace
from tests.framework.support import events, spec
from unit.runtime import ProcessPlan, ReloadPlan
from unit.runtime.errors import StaleServiceError

CODE = '''
from tests.framework.support import events

class Unit:
    def __init__(self, ctx, config):
        self.version = VERSION
        self.setting = config["revision"]
        events.append((str(self.version), str(self.setting)))
        if PROVIDE:
            ctx.provide(ctx.manifest.provides.services[0], self)
'''


@pytest.mark.covers(edges=("ctrl", "decl"), ladder=(1, 2), kinds=("framework", "logic"))
@pytest.mark.parametrize("outcome", ["commit", "rollback", "late", "fenced", *CONTROL_SERVICES])
def test_self_reload_is_part_of_the_decision(harness: Harness, tmp_path: Path, pkg: str, outcome: str,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    h = harness
    cp = ControlPlane(h.ctx, host=h.first.host, bind="127.0.0.1", state_dir=tmp_path / "self")
    units = [spec(f"{pkg}.u{i}", f"{pkg}.u{i}:Unit", process=["control"], provides=[service],
                  config={"revision": {"type": "int", "default": 1}} if i == 0 else {},
                  reads=[] if i == 0 else ["revision"]) for i, service in enumerate(CONTROL_SERVICES)]

    def source(version: int) -> dict[str, str]:
        files: dict[str, str] = {f"engine/{pkg}/__init__.py": cp.blobs.put(b"")}
        for i, name in enumerate(CONTROL_SERVICES):
            code = CODE.replace("VERSION", str(version)).replace("PROVIDE", str(version == 1 or name != outcome))
            files[f"engine/{pkg}/u{i}.py"] = cp.blobs.put(code.encode())
        return files

    before, after = source(1), source(2)
    root = cp.snapshot(before)
    cp.runtime.load_process_plan(ProcessPlan(cp.proc, OLD, units, code_root=str(root))).unwrap()
    original = [cp.service(name) for name in CONTROL_SERVICES]
    for digest in after.values():
        data = cp.blobs.get(digest)
        assert data is not None
        h.sup.blobs.put(data)
    h.coord.local = cp.local
    reload = ReloadPlan([u.manifest.unit.entry_module for u in units], units_to_reload=units)
    control = ProcActions(cp.proc, config={"revision": 2}, reload=reload)
    h.action_plan = msgspec.structs.replace(h.action_plan, control=control)
    remote = h.sup.call
    expected = 2 if outcome == "commit" else 1
    observed: list[str] = []

    def versions() -> set[tuple[int, int]]:
        return {(cp.service(name).version, cp.service(name).setting) for name in CONTROL_SERVICES}

    async def call(p: ProcId, msg: msgspec.Struct, *, timeout: float | None = None) -> Result[msgspec.Struct]:
        if isinstance(msg, (Abort, Commit)):
            observed.append(type(msg).__name__)
            assert cp.local.change is None and h.coord.log.decision(msg.change_id) == type(msg).__name__.lower()
            if outcome != "fenced":
                assert cp.runtime.resources.pending is None
                assert versions() == {(expected, expected)}
        return await remote(p, msg, timeout=timeout)

    async def main() -> None:
        monkeypatch.setattr(h.sup, "call", call)
        if outcome == "late":
            assert trace("Control", "mutant-ForgetLocal")[-1]["op"] == "LateAbort"
            execute = cp.local.execute

            def late(cid: int):
                assert cp.local.abort(cid - 1) == []
                assert cp.local.change is not None and cp.local.change.change_id == cid
                return execute(cid)

            monkeypatch.setattr(cp.local, "execute", late)
        if outcome == "fenced":
            undo = cp.local.abort

            def fail_reverse(cid: int):
                cp.runtime.faults.add(f"load:{units[0].id}")
                return undo(cid)

            monkeypatch.setattr(cp.local, "abort", fail_reverse)
        if outcome in {"rollback", "late", "fenced"}:
            h.coord.faults.add("after_execute")
        events.clear()
        await h.coord.start()
        result = await h.coord.submit(ChangeSet(OLD, files={k: v for k, v in after.items()}, config={"revision": 2}))
        assert result.status == ("committed" if outcome == "commit" else "failed" if outcome == "fenced" else "aborted")
        assert observed == (["Commit"] if outcome == "commit" else ["Abort"]) * 2
        assert h.coord.recovery_required == (outcome == "fenced")
        if outcome == "fenced":
            assert any(d.code == "control.rollback_failed" for d in result.diagnostics)
            assert cp.runtime.resources.pending == result.change_id
            assert (await h.coord.submit(ChangeSet(OLD))).status == "failed"
            return
        assert versions() == {(expected, expected)} and not cp.control_problems("inspect")
        assert events == [("2", "2")] * 4 + ([("1", "1")] * 4 if expected == 1 else [])
        if outcome in CONTROL_SERVICES:
            assert any(d.code == "control.unit_missing" for d in result.diagnostics)
        for service in original:
            with pytest.raises(StaleServiceError):
                _ = service.version

    try:
        asyncio.run(main())
    finally:
        cp.close()
