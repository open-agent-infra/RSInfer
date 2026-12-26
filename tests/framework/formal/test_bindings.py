"""Fail closed when the vocabulary or the checked specification changes."""
from __future__ import annotations

import json
import re
from typing import get_args

import msgspec
import pytest

from core.change import protocol as change
from core.change.participant import Phase
from core.change.queue import Lane
from core.change.types import WhenBusy
from core.context.resources import ResourceKind
from core.control import protocol as control
from core.control.host import CONTROL_SERVICES
from core.ipc import records, stream
from core.ipc.rpc import RpcFrame
from core.supervisor import protocol as supervisor
from core.supervisor.supervisor import ProcState
from platforms.fake import _DTYPE_BYTES
from platforms.torch_eager import DTYPES
from tests.framework.formal.replay import ROOT, RUNS
from tests.framework.formal.run import cases
from unit.runtime import InstanceState

MODELS = set("""
Transaction Participant SequentialTransactions Incarnation Collective Imports Impact Staging Manifest
DrainGate EpochPause PrepareWaves Lease Mesh Admission Retention Control ProcessRPC Snapshots Publication
UnitLifecycle Slices Config Resources ShmRing RingOwner TcpMux Reconnect RpcWaiters KernelLinks Refit
StopHold CapturePool VirtualMapping ArtifactBuild
Flights Rebase Requests Domains Buckets Recovery CapacityGate Pool Tracking PrefixLeases MatchMemo
WorkerQueue BatchDelta UploadSlots CommGroups ReplayTicket DirtyTail SpecBounds AcceptRing HttpGate SendLock
""".split())

# Pin names, versions and observable fields. No generated copy of the implementation.
CHANGE = """
change.prepare@1 Prepare change_id identity actions coordinator_timeout_s skip_builds
change.prepared@1 Prepared change_id diagnostics
change.drain@1 Drain change_id timeout_s
change.drained@1 Drained change_id outcomes
change.pause@1 Pause change_id after_epoch
change.paused@1 Paused change_id epoch incarnation key
change.execute@1 Execute change_id ready
change.executed@1 Executed change_id report diagnostics
change.commit@2 Commit change_id
change.committed@1 Committed change_id identity
change.resume@1 Resume change_id identity epoch
change.abort@1 Abort change_id
change.resumed@1 Resumed change_id identity rolled_back snapshots units
change.keepalive@1 KeepAlive change_id
change.alive@1 Alive change_id
change.query_decision@1 QueryDecision change_id
change.decision@1 Decision change_id decision
"""
PROCESS = """
proc.spec@1 ProcSpec proc identity plan control bind_address env gpus platform platform_options tunables incarnation start_paused start_epoch
agent.register@1 Register host agent platform
agent.registered@1 Registered accepted diagnostics
agent.heartbeat@1 Heartbeat host procs
agent.exited@1 Exited proc incarnation exit_code killed
blobs.fetch@1 FetchBlobs hashes
blobs.blobs@1 Blobs blobs missing
agent.materialize@1 Materialize identity files keep
agent.materialized@1 Materialized identity path fetched reused
agent.spawn@1 Spawn spec
agent.spawned@1 Spawned proc local_pid
agent.stop@1 Stop proc timeout_s incarnation
agent.stopped@1 Stopped proc exit_code killed
agent.alloc_shm@1 AllocShm proc purpose
agent.shm_allocated@1 ShmAllocated name
proc.check_in@1 CheckIn proc incarnation identity endpoints units diagnostics sys_path module_files device_arch
proc.checked_in@1 CheckedIn
proc.publish_endpoint@1 PublishEndpoint proc incarnation channel address
proc.lookup@1 Lookup proc channel
proc.found@1 Found address
proc.status@1 Status
proc.status_report@1 ProcStatusReport proc identity epoch units paused diagnostics
proc.introspect@1 Introspect
proc.introspection@1 ProcIntrospection proc identity units reads artifacts config
"""
API = """
api.status@1 ApiStatus
api.status_report@1 ApiStatusReport identity state_version recovery_required busy queued procs control_units
api.have_blobs@1 HaveBlobs hashes
api.missing_blobs@1 MissingBlobs hashes
api.put_blobs@1 PutBlobs blobs
api.blobs_stored@1 BlobsStored count
api.check@1 ApiCheck change
api.checked@1 ApiChecked candidate plan diagnostics
api.apply@1 ApiApply change dry_run
api.applied@1 ApiApplied result
api.submit_change@1 SubmitChange cs
api.change_queued@1 ChangeQueued queued
api.introspect@1 ApiIntrospect
api.introspection@1 ApiIntrospection procs control
api.logs@1 ApiLogs since
api.log_records@1 ApiLogRecords changes events
"""


def model(name: str) -> str:
    return (ROOT / "models" / f"{name}.tla").read_text()


def vocabulary(name: str, symbol: str) -> set[str]:
    match = re.search(rf"^{symbol} == \{{([^}}]+)\}}", model(name), re.MULTILINE)
    assert match, (name, symbol)
    return set(re.findall(r'"([^"]+)"', match[1]))


@pytest.mark.parametrize("registry,text", [(change.MESSAGES, CHANGE), (supervisor.MESSAGES, PROCESS),
                                           (control.MESSAGES, API)], ids=["change", "supervisor", "api"])
def test_wire_contract(registry: list[tuple[str, type[msgspec.Struct]]], text: str) -> None:
    rows = [" ".join((name, cls.__name__, *cls.__struct_fields__)) for name, cls in registry]
    assert sorted(rows) == sorted(text.strip().splitlines())
    registered = supervisor.control_registry().known()
    assert all(name in registered for name, _ in registry)


def test_stream_and_platform_contracts() -> None:
    assert (stream._MARK, stream._RECORD.format, stream._FRAME.format) == (2**32 - 1, "<II", "<QQQB")
    offsets = [stream._O_MAGIC, stream._O_CAP, stream._O_HEAD, stream._O_TAIL, stream._O_WBEAT,
               stream._O_RBEAT, stream._O_WCLOSED, stream._O_RCLOSED, stream._O_WGEN]
    assert offsets == list(range(0, 72, 8)) and stream._HEADER >= offsets[-1] + 8
    assert stream._L_WRITER != stream._L_READER
    assert all(stream._pad(n) == 8 * ((n + 7) // 8) for n in range(1025))
    assert RpcFrame.__struct_fields__ == ("kind", "id", "env", "diagnostics")
    assert records.OpenRecord.__struct_fields__ == ("schema", "epoch", "sections", "rank")
    assert stream.StreamAddress.__struct_fields__ == ("host", "shm", "tcp")
    assert _DTYPE_BYTES == {name: dt.itemsize for name, dt in DTYPES.items()}
    assert ResourceKind.GRAPH > ResourceKind.DESCRIPTOR > ResourceKind.HANDLE > ResourceKind.BACKING


def test_phase_and_message_projection() -> None:
    kinds = vocabulary("Transaction", "Kinds")
    assert kinds == vocabulary("SequentialTransactions", "Kinds")
    assert kinds == set(re.findall(r'^(\w+)\(t\) ==', model("Participant"), re.MULTILINE))
    assert kinds | {"KeepAlive", "QueryDecision"} == {cls.__name__ for _, cls in change.MESSAGES} - {
        "Prepared", "Drained", "Paused", "Executed", "Committed", "Resumed", "Alive", "Decision"}
    phases = vocabulary("Participant", "Phases") - {"idle"}
    for name, waiting in [("Slices", "preparing"), ("DrainGate", "draining"), ("EpochPause", "pausing")]:
        assert f'phase = "{waiting}"' in model(name)
        phases.add(waiting)
    assert phases == set(get_args(Phase))
    assert vocabulary("Lease", "Answers") - {"silent", "stale"} == set(get_args(change.DecisionKind.__value__))
    assert vocabulary("DrainGate", "Modes") == set(get_args(WhenBusy))
    assert set(get_args(Lane)) == {"fault", "internal", "normal"}
    assert vocabulary("ProcessRPC", "States") == set(get_args(ProcState))
    assert vocabulary("UnitLifecycle", "States") == {s.value for s in InstanceState}
    assert vocabulary("Control", "Services") == set(CONTROL_SERVICES)
    order = {k: int(n) for k, n in re.findall(r"(\w+) \|-> (\d+)", model("Resources"))}
    assert order == {k.name: k.value for k in ResourceKind}
    assert vocabulary("Resources", "Kinds") == set(order)


def test_all_models_have_checked_cases_and_controls() -> None:
    declared = cases()
    assert len({c["name"] for c in declared}) == len(declared)
    modules = {f.stem for f in (ROOT / "models").glob("*.tla")}
    assert modules == MODELS
    for prefix in ["mutant-", "witness-"]:
        assert modules == {c["module"] for c in declared if c["name"].startswith(prefix)}
    checked = [c for c in declared if not c["expected"]]
    assert modules == {c["module"] for c in checked}
    for c in declared:
        if c["name"].startswith("mutant-"):
            assert any(n["module"] == c["module"] and c["expected"] in n["invariants"] + n["properties"]
                       for n in checked)
    results = json.loads((RUNS / "report.json").read_text())
    assert [r["name"] for r in results] == [c["name"] for c in declared], "regenerate the complete suite"
    for r, c in zip(results, declared, strict=True):
        assert all(r[k] == v for k, v in c.items())
        assert (RUNS / c["name"] / f"{c['module']}.tla").read_text() == model(c["module"])
        assert r["distinct_states"] > 0
        assert r["outcome"] == ("counterexample" if c["expected"] else "checked")
