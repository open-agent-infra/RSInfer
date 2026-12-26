"""Replay the group barrier, lease fence and durable decision against two real participants."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path

import msgspec
import pytest

from core.change.coordinator import _Abort, _Run
from core.change.protocol import Abort, Commit, Execute, Pause, Paused, Prepare, Resume, execution_key
from core.change.types import ActionPlan, ChangeSet, ProcActions, UnitAction
from core.common.ids import Identity, ProcId
from core.common.result import Failed
from core.supervisor import Mesh, Topology
from core.supervisor.protocol import CheckIn
from tests.framework.change.harness import OLD, Harness, harness as harness
from unit.runtime import ProcessPlan

ROOT = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("FORMAL_RUNS", ROOT / ".runs"))
NEW = Identity("new")


@pytest.mark.parametrize("fault", ["change_id", "incarnation", "epoch", "key", "absent"])
def test_a_single_mismatched_ready_field_fences_the_group(harness: Harness, fault: str) -> None:
    h = harness
    actions = [ProcActions(p, plan_after=ProcessPlan(p, NEW, [h.unit], collective=True)) for p in h.hosts]
    run = _Run(1, ChangeSet(OLD), ActionPlan(procs=actions), NEW, prepared=actions,
               old_topology=Topology([], Mesh({"tp": 2}), [], []))
    receipts: dict[ProcId, msgspec.Struct] = {}
    for a in actions:
        h.sup.procs[a.proc].checkin = CheckIn(a.proc, 2, OLD, {}, [], [], [], [])
        receipts[a.proc] = Paused(1, 7, 2, execution_key(NEW, a))
    if fault == "absent":
        del receipts[h.target]
    else:
        receipts[h.target] = msgspec.structs.replace(receipts[h.target], **{fault: "other" if fault == "key" else 9})
    with pytest.raises(_Abort) as abort:
        h.coord._check_ready(run, receipts)
    assert abort.value.diags[0].code == ("change.group_mismatch" if fault == "epoch" else "change.stale_ready")
    assert not h.coord.log.events("group_ready")


@pytest.mark.parametrize("witness", ["NeverLocalAbort", "NeverNormalCommit", "NeverRestoreOld", "NeverRestoreNew"])
def test_group_receipts_and_lease_fence(harness: Harness, witness: str) -> None:
    folder = RUNS / f"witness-{witness}"
    info = json.loads((folder / "result.json").read_text())
    trace = (folder / "trace.json").read_bytes()
    assert info["expected"] == witness and info["trace_sha256"] == hashlib.sha256(trace).hexdigest()
    assert info["model_sha256"] == hashlib.sha256((ROOT / "models/Collective.tla").read_bytes()).hexdigest()
    h = harness
    procs = list(h.hosts)
    actions = [ProcActions(p, actions=[UnitAction(h.unit.id, "install")],
                           plan_after=ProcessPlan(p, NEW, [h.unit], collective=True)) for p in procs]
    cs = ChangeSet(OLD)
    cid = h.coord.log.begin(cs)
    run = _Run(cid, cs, ActionPlan(procs=actions), NEW, prepared=actions, old_topology=Topology([], Mesh({"tp": 2}), [], []))
    receipts: dict[ProcId, msgspec.Struct] = {}

    async def replay() -> None:
        for p, a in zip(procs, actions, strict=True):
            h.sup.procs[p].checkin = CheckIn(p, 0, OLD, {}, [], [], [], [])
            (await h.call(p, Prepare(cid, NEW, a, 60))).unwrap()
        for state in json.loads(trace)["states"][1:]:
            event = state["event"]
            op, index = event["op"], event["tx"]
            if op == "Ready":
                p = procs[index - 1]
                receipts[p] = (await h.call(p, Pause(cid, None))).unwrap()
                if len(receipts) == 1:
                    with pytest.raises(_Abort):
                        h.coord._check_ready(run, receipts)
            elif op == "Enter":
                bad = {**receipts, h.first: Paused(cid, None, 999, "stale")}
                with pytest.raises(_Abort):
                    h.coord._check_ready(run, bad)
                h.coord._check_ready(run, receipts)
                assert len(run.ready) == 2
                for p in procs:
                    assert isinstance(await h.call(p, Execute(cid, Paused(cid, None, 999))), Failed)
                    (await h.call(p, Execute(cid, run.ready[p]))).unwrap()
            elif op == "Execute":
                assert h.unit_of(procs[index - 1]).version == 2
            elif op == "Reject":
                for p in procs:
                    (await h.call(p, Abort(cid))).unwrap()
                    assert not h.hosts[p].paused and h.unit_of(p).version == 1
            elif op == "Decide":
                h.coord.log.decide(cid, "commit")
            elif op == "Ack":
                p = procs[index - 1]
                (await h.call(p, Commit(cid))).unwrap()
                assert h.hosts[p].paused and h.hosts[p].runtime.resources.pending == cid
            elif op == "Resume":
                assert all(h.unit_of(p).commits == 1 for p in procs)
                for p in procs:
                    (await h.call(p, Resume(cid, NEW))).unwrap()
                    assert not h.hosts[p].paused and h.hosts[p].runtime.resources.pending is None
            elif op == "Fail":
                if h.coord.log.decision(cid) is None:
                    h.coord.log.decide(cid, "abort")
                for p in procs:
                    assert isinstance(await h.call(p, Abort(cid)), Failed)
                    assert h.hosts[p].paused and h.unit_of(p).version == 2
            elif op in ("Stopped", "Restart", "Check", "Reopen"):
                assert all(host.paused for host in h.hosts.values())
                expected = "commit" if witness == "NeverRestoreNew" else "abort"
                assert h.coord.log.decision(cid) == expected
            else:
                pytest.fail(f"unrecognized collective event {op!r}")

    asyncio.run(replay())
