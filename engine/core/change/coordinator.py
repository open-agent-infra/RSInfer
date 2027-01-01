"""The change coordinator (doc/specs/change.md §4): every change goes through it.

RECEIVED → CHECKED → PLANNED → PREPARING → PREPARED → PAUSING → EXECUTING → COMMITTED,
and from any of them to ABORTING → ABORTED. One change at a time; the rest wait in
the queue. It does not decide what to touch (``core.deps`` plans) and executes
nothing itself (participants do); it sequences phases and tells the truth about
the outcome.

Participants that voted ``Prepared`` cannot decide alone (§4.7), so the
coordinator renews their lease with ``KeepAlive`` while a change runs, writes
its decision to the event log before sending ``Commit``/``Abort``, answers
``QueryDecision`` from the log, and retries Commit/Resume within bounded limits.
No participant resumes before every Commit is confirmed. A missing acknowledgement
requires engine recovery, even when the failure detector reports a process lost.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

import msgspec

from core.change.config import ChangeTunables
from core.change.eventlog import EventLog
from core.change.faults import Faults
from core.change.protocol import (
    Abort,
    Commit,
    Committed,
    Decision,
    DecisionKind,
    Drain,
    Drained,
    Execute,
    Executed,
    KeepAlive,
    Pause,
    Paused,
    Prepare,
    Prepared,
    QueryDecision,
    Resume,
    Resumed,
    execution_key,
)
from core.change.queue import ChangeQueue, Queued
from core.change.state import IdentityFn, IdentityManifest, apply_changeset, identity_of
from core.change.types import EMPTY, ActionPlan, ChangeResult, ChangeSet, ChangeStatus, ProcActions
from core.common.ids import HostId, Identity, ProcId, UnitId
from core.common.messages import Envelope
from core.common.result import Diagnostic, Failed, Ok, Result, diag, fail
from core.supervisor.protocol import ProcStatusReport, Status
from core.supervisor.supervisor import RENDEZVOUS_GEN_ENV as RENDEZVOUS_GEN_ENV, Loss, ProcStatus, Supervisor
from core.supervisor.topology import Topology
from unit.runtime.types import InstanceState, ProcessPlan, ReloadReport

COMPONENT = "change"


class PlanInput(msgspec.Struct, frozen=True):
    cs: ChangeSet
    base_identity: Identity
    base: IdentityManifest
    new: IdentityManifest
    procs: list[ProcStatus]


class Checker(Protocol):
    """``core.manifest``: static checks; nothing runs if they fail."""

    def check(self, inp: PlanInput) -> Awaitable[Result[None]]: ...


class Planner(Protocol):
    """``core.deps``: what each process has to do."""

    def plan(self, inp: PlanInput) -> Awaitable[Result[ActionPlan]]: ...


class LocalParticipant(Protocol):
    """The control-plane process itself, for ``ActionPlan.control`` (its control-plane units).
    The coordinator runs one change at a time, so between two of its steps the control
    process is at a safe point; there is nothing to pause."""

    def prepare(self, change_id: int, identity: Identity, actions: ProcActions,
                files: dict[str, str]) -> Awaitable[Result[None]]: ...

    def execute(self, change_id: int) -> Result[None]: ...

    def commit(self, change_id: int) -> None: ...

    def abort(self, change_id: int) -> list[Diagnostic]:
        """Undo the change here; an error among the diagnostics means the undo did not finish."""
        ...


class AcceptAll:
    async def check(self, inp: PlanInput) -> Result[None]:
        return Ok(None)


class _Abort(Exception):
    def __init__(self, diags: list[Diagnostic]) -> None:
        super().__init__("; ".join(str(d) for d in diags))
        self.diags = diags


def _blobs_of(cs: ChangeSet) -> set[str]:
    """Blob hashes a change-set refers to: file contents and artifacts."""
    return {*(h for h in cs.files.values() if h is not None), *cs.artifacts.values()}


class _Vanish(Exception):
    """Injected: the coordinator goes silent in the middle of a change."""


@dataclass
class _Run:
    """Book-keeping of one change in flight, for the abort path."""

    id: int
    cs: ChangeSet
    plan: ActionPlan
    identity: Identity
    asked: list[ProcActions] = field(default_factory=list[ProcActions])
    """Participants sent ``Prepare``: they get ``Abort`` if the change fails."""
    prepared: list[ProcActions] = field(default_factory=list[ProcActions])
    restarted: list[ProcId] = field(default_factory=list[ProcId])
    spawned: list[ProcId] = field(default_factory=list[ProcId])
    stopped: list[ProcId] = field(default_factory=list[ProcId])
    """Stopped by the plan; the supervisor keeps their specs until commit, so abort can restart them."""
    old_topology: Topology | None = None
    """The topology when the change started; abort puts it back."""
    timings: dict[str, float] = field(default_factory=dict[str, float])
    reports: dict[str, ReloadReport] = field(default_factory=dict[str, ReloadReport])
    diags: list[Diagnostic] = field(default_factory=list[Diagnostic])
    """Reported by participants along the way (e.g. one-shot prepares)."""
    drain_outcomes: dict[str, int] = field(default_factory=dict[str, int])
    executing: bool = False
    """``Execute`` went out: a participant may still be in it, or undo a reload, when ``Abort`` comes."""
    ready: dict[ProcId, Paused] = field(default_factory=dict[ProcId, Paused])
    epoch: int | None = None
    retiring_group: bool = False
    lost: asyncio.Event = field(default_factory=asyncio.Event)
    was_grouped: bool = False
    _t: float = field(default_factory=time.monotonic)

    @property
    def grouped(self) -> bool:
        return (self.was_grouped or self.retiring_group
                or any(pa.collective for pa in self.plan.procs)
                or any(s.collective for s in self.plan.spawn))

    def lap(self, phase: str) -> None:
        now = time.monotonic()
        self.timings[phase] = now - self._t
        self._t = now


class Coordinator:
    def __init__(
        self, supervisor: Supervisor, log: EventLog, *, planner: Planner, checker: Checker | None = None,
        identity_fn: IdentityFn = identity_of, tun: ChangeTunables | None = None,
        local: LocalParticipant | None = None,
    ) -> None:
        self.sup = supervisor
        self.log = log
        self.planner = planner
        self.checker = checker or AcceptAll()
        self.identity_fn = identity_fn
        self.local = local
        self.tun = tun or ChangeTunables()
        if self.tun.commit_attempts < 1 or self.tun.commit_retry_interval_s < 0 \
                or not 0 < self.tun.commit_ack_timeout_s < float("inf"):
            raise ValueError("commit limits must be positive and finite; retry interval must be nonnegative")
        if self.tun.blob_prune_batch < 1 or self.tun.blob_prune_interval_s < 0:
            raise ValueError("change.blob_prune_batch must be positive, change.blob_prune_interval_s nonnegative")
        self.recovery_required = False
        self.identity: Identity = EMPTY
        self.manifest = IdentityManifest()
        self.state_version = 0
        self._unpersisted: set[tuple[ProcId, UnitId]] = set()
        self.queue = ChangeQueue()
        self._prune_due_at = 0.0
        self.faults = Faults()
        """Fault points for tests (``core.change.faults.POINTS``)."""
        self.busy = False
        self.fatal = asyncio.Event()
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._running: _Run | None = None
        self._background: set[asyncio.Task[Any]] = set()
        self.on_result: list[Callable[[ChangeResult], None]] = []
        self._launch_id = uuid.uuid4().hex[:8]
        self._launch_gen = 0

    def process_loss(self, loss: Loss) -> None:
        run = self._running
        self.log.event(run.id if run else None, loss.kind, msgspec.to_builtins(loss))
        print(f"core.change: {loss.kind} on {loss.host}: {loss.reason}", flush=True)
        if run is not None and run.grouped:
            run.lost.set()
            return
        self.recovery_required = True
        self.fatal.set()
        self._spawn(self.sup.terminate_all())

    # ------------------------------------------------------------ queue

    async def start(self) -> None:
        self.sup.handlers[QueryDecision] = self._on_query
        self._task = asyncio.create_task(self._worker())

    def close(self) -> None:
        self.sup.handlers.pop(QueryDecision, None)
        for t in [*self._background, *([self._task] if self._task else [])]:
            t.cancel()

    def enqueue(self, cs: ChangeSet, *, dry_run: bool = False) -> asyncio.Future[ChangeResult]:
        fut: asyncio.Future[ChangeResult] = asyncio.get_running_loop().create_future()
        invalid = self._invalid(cs)
        if invalid:  # rejected as soon as it is received (§6)
            cid = self.log.begin(cs)
            self._deliver(fut, self._done(cid, self._result("failed", cid, cs, None, None, invalid)))
            return fut
        self.queue.push(Queued(cs, dry_run, data={"future": fut}))
        self._wake.set()
        return fut

    def _invalid(self, cs: ChangeSet) -> list[Diagnostic]:
        out: list[Diagnostic] = []
        if cs.source == "internal" and cs.computed_under is None:
            out.append(diag(COMPONENT, "receive", "an internal change must say which identity it was computed under",
                            code="change.missing_computed_under", hint="set computed_under"))
        if cs.state_only:
            touched = [name for name, changed in [
                ("files", bool(cs.files)), ("config", bool(cs.config)), ("deps", bool(cs.deps)),
                ("topology", cs.topology is not None), ("artifacts", bool(cs.artifacts))] if changed]
            if touched:
                out.append(diag(COMPONENT, "receive",
                                f"a state-only change cannot change {touched}: the identity would not say what runs",
                                code="change.state_only_with_content",
                                hint="submit it as a change that produces a new identity"))
        return out

    def _deliver(self, fut: object, result: ChangeResult) -> None:
        assert isinstance(fut, asyncio.Future)
        if not fut.done():
            fut.set_result(result)  # type: ignore[union-attr]
        for cb in self.on_result:
            try:
                cb(result)
            except Exception as e:  # noqa: BLE001 - an observer must not kill the change worker
                self.log.event(None, "observer_failed", {"error": f"{type(e).__name__}: {e}"})

    async def submit(self, cs: ChangeSet, *, dry_run: bool = False) -> ChangeResult:
        return await self.enqueue(cs, dry_run=dry_run)

    async def _worker(self) -> None:
        while True:
            item, dropped = self.queue.pop(self.identity)
            for d in dropped:
                self._finish_dropped(d)
            if item is None:
                self._wake.clear()
                await self._wake.wait()
                continue
            self.busy = True
            try:
                result = await self._run(item)
            except Exception as e:  # noqa: BLE001 - the coordinator must outlive any change
                result = self._result("failed", -1, item.cs, None, None,
                                      [diag(COMPONENT, "internal", f"{type(e).__name__}: {e}",
                                            code="change.internal_error")])
            finally:
                self.busy = False
            self._deliver(item.data["future"], result)
            try:
                await self.prune_if_due()
            except Exception as e:  # noqa: BLE001 - retention must not stop the queue
                self.log.event(None, "prune_failed", {"error": f"{type(e).__name__}: {e}"})

    def _finish_dropped(self, item: Queued) -> None:
        cid = self.log.begin(item.cs)
        result = self._result("dropped", cid, item.cs, None, None, [diag(
            COMPONENT, "queue", f"computed under {item.cs.computed_under}, current is {self.identity}",
            code="change.stale_internal", severity="info", hint="the unit recomputes it next cycle")])
        self.log.finish(result)
        self.log.event(cid, "dropped_stale_internal", {"computed_under": item.cs.computed_under})
        self._deliver(item.data["future"], result)

    def _result(self, status: ChangeStatus, cid: int, cs: ChangeSet, new: Identity | None,
                run: _Run | None, diags: list[Diagnostic], plan: ActionPlan | None = None,
                old: Identity | None = None) -> ChangeResult:
        """``old``: the running identity before the change (internal changes do not check ``cs.base``)."""
        return ChangeResult(
            status=status, change_id=cid, old_identity=old if old is not None else self.identity,
            new_identity=new, plan=run.plan if run else plan, timings=dict(run.timings) if run else {},
            drain_outcomes=dict(run.drain_outcomes) if run else {},
            restarted=list(run.restarted) if run else [], reports=dict(run.reports) if run else {},
            state_version=self.state_version, diagnostics=diags,
        )

    def _fault(self, point: str) -> None:
        if self.faults.take(point):
            raise _Abort([diag(COMPONENT, point, f"fault injected at {point}", code="change.injected_fault")])

    def _spawn(self, coro: Coroutine[Any, Any, object]) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    # ------------------------------------------------------- decisions (§4.7)

    def decision_of(self, change_id: int) -> DecisionKind:
        decided = self.log.decision(change_id)
        if decided is not None:
            return decided
        if self._running is not None and self._running.id == change_id:
            return "pending"
        return "abort" if self.log.known(change_id) else "unknown"  # never decided commit: presumed abort

    async def _on_query(self, env: Envelope, msg: msgspec.Struct) -> Result[msgspec.Struct]:
        assert isinstance(msg, QueryDecision)
        if self.faults.armed("no_decisions") or self.faults.silent(msg.change_id):
            return fail(COMPONENT, "query", "the coordinator does not answer (injected)", code="change.injected_fault")
        return Ok(Decision(msg.change_id, self.decision_of(msg.change_id)))

    async def _keepalive(self, run: _Run) -> None:
        """Renew every participant's lease, also through long phases such as restarts."""
        interval = self.tun.keepalive_interval_s
        while True:
            await asyncio.sleep(interval)
            if self.faults.silent(run.id) or self.faults.quiet:
                continue
            for pa in list(run.asked):
                self._spawn(self._call(pa.proc, KeepAlive(run.id), timeout=interval))

    def _vanish(self, run: _Run, phase: str) -> ChangeResult:
        self.faults.silence(run.id)
        return self._done(run.id, self._result("aborted", run.id, run.cs, None, run, [diag(
            COMPONENT, phase, "coordinator vanished (injected)", code="change.injected_fault")]))

    # ------------------------------------------------------------- one change

    async def _run(self, item: Queued) -> ChangeResult:
        cid = self.log.begin(item.cs)
        try:
            return await self._run_begun(item, cid)
        except Exception as e:  # noqa: BLE001 - a begun change always ends with a durable outcome
            diags = [diag(COMPONENT, "internal", f"{type(e).__name__}: {e}", code="change.internal_error")]
            if self.recovery_required:
                diags.append(diag(COMPONENT, "internal", "the change failed inside its transaction; restart the "
                                  "engine", code="change.recovery_required"))
            return self._done(cid, self._result("failed", cid, item.cs, None, None, diags))

    async def _run_begun(self, item: Queued, cid: int) -> ChangeResult:
        cs = item.cs
        old = self.identity
        t0 = time.monotonic()
        if self.recovery_required:
            return self._done(cid, self._result("failed", cid, cs, None, None, [diag(
                COMPONENT, "check", "a previous change is unresolved; restart the engine",
                code="change.recovery_required")]))
        # RECEIVED -> CHECKED
        if cs.source != "internal" and cs.base != old:
            return self._done(cid, self._result("failed", cid, cs, None, None, [diag(
                COMPONENT, "check", f"base {cs.base!r} is not the running identity {self.identity!r}",
                code="change.stale_base", hint="rebase the change on the current identity")]))
        new_manifest = apply_changeset(self.manifest, cs)
        missing = self.sup.blobs.missing(_blobs_of(cs))
        if missing:
            return self._done(cid, self._result("failed", cid, cs, None, None, [diag(
                COMPONENT, "check", f"{len(missing)} file or artifact contents are not in the blob store",
                code="change.missing_blobs", hint="upload them before submitting")]))
        inp = PlanInput(cs, self.identity, self.manifest, new_manifest, self.sup.status())
        try:
            checked = await self.checker.check(inp)
        except Exception as e:  # noqa: BLE001 - the checks come from a unit (core.manifest)
            checked = fail(COMPONENT, "check", f"the static checks raised {type(e).__name__}: {e}",
                           code="change.check_crashed")
        if isinstance(checked, Failed):
            return self._done(cid, self._result("failed", cid, cs, None, None, checked.diagnostics))
        # CHECKED -> PLANNED
        try:
            planned = await self.planner.plan(inp)
        except Exception as e:  # noqa: BLE001 - the plan comes from a unit (core.deps)
            planned = fail(COMPONENT, "plan", f"the impact analysis raised {type(e).__name__}: {e}",
                           code="change.plan_crashed")
        if isinstance(planned, Failed):
            return self._done(cid, self._result("failed", cid, cs, None, None, planned.diagnostics))
        if self.fatal.is_set():
            return self._done(cid, self._result("failed", cid, cs, None, None, [diag(
                COMPONENT, "plan", "process lost during analysis", code="change.recovery_required")]))
        plan = planned.value
        notes = [*checked.diagnostics, *planned.diagnostics]  # warnings found on the way
        try:
            new_identity = old if cs.state_only else self.identity_fn(new_manifest)
        except Exception as e:  # noqa: BLE001 - the identity comes from a unit (core.identity)
            return self._done(cid, self._result("failed", cid, cs, None, None, [diag(
                COMPONENT, "identity", f"cannot compute the identity: {type(e).__name__}: {e}",
                code="change.no_identity")], plan=plan))
        if item.dry_run:
            return self._done(cid, self._result("planned", cid, cs, new_identity, None, notes, plan=plan))
        if plan.restart_engine:
            why = "; ".join(plan.notes) or "the change touches the framework core"
            return self._done(cid, self._result("failed", cid, cs, None, None, [*notes, diag(
                COMPONENT, "plan", f"the engine must restart: {why}", code="escalate.restart_engine",
                hint="restart the engine from the new source")], plan=plan))
        was_grouped = any(rec.spec.plan.collective for rec in self.sup.procs.values() if rec.state != "STOPPED")
        run = _Run(cid, cs, plan, new_identity, old_topology=self.sup.topology, was_grouped=was_grouped)
        run.diags += notes
        run.timings["check+plan"] = time.monotonic() - t0
        self.log.record_identity(new_identity, new_manifest, old if old != EMPTY else None)
        self._running = run
        keepalive = asyncio.create_task(self._keepalive(run))
        try:
            return await self._transact(run, old, new_manifest)
        except Exception:
            self.recovery_required = True  # unexpected inside the transaction: participants may hold part of it
            if run.grouped:
                await self.sup.terminate_all()
                self.fatal.set()
            raise
        finally:
            keepalive.cancel()
            self._running = None

    async def _transact(self, run: _Run, old: Identity, new_manifest: IdentityManifest) -> ChangeResult:
        cid, cs = run.id, run.cs
        try:
            self._fault("after_check")
            await self._prepare(run, new_manifest)
            if self.faults.take("vanish_after_prepare"):
                raise _Vanish("prepare")
            self._fault("after_prepare")
            await self._pause(run)
            self._fault("after_pause")
            await self._execute(run, new_manifest)
            self._fault("after_execute")
        except _Abort as e:
            undo = await self._abort(run)
            status = "failed" if self.recovery_required else "aborted"
            return self._done(cid, self._result(status, cid, cs, None, run, [*run.diags, *e.diags, *undo], old=old))
        except _Vanish as e:
            return self._vanish(run, str(e))
        status, diags = await self._commit(run)
        # The decision is durable and the other participants serve the new identity,
        # so it is current even when a participant could not be brought along.
        self.identity = run.identity
        self.manifest = new_manifest
        if status == "committed":
            if cs.state_only:
                self.state_version += 1
            self._unpersisted = (self._unpersisted - self._superseded(run)) | self._state_targets(run)
        return self._done(cid, self._result(status, cid, cs, run.identity, run, [*run.diags, *diags], old=old))

    def _done(self, cid: int, result: ChangeResult) -> ChangeResult:
        self.log.finish(result)
        return result

    async def _call(self, proc: ProcId, msg: msgspec.Struct, timeout: float | None = None
                    ) -> Result[msgspec.Struct]:
        reply = await self.sup.call(proc, msg, timeout=timeout or self.sup.tun.rpc_timeout_s)
        if isinstance(msg, (Drain, Pause, Execute)) and isinstance(reply, Ok):
            expected = Drained if isinstance(msg, Drain) else Paused if isinstance(msg, Pause) else Executed
            if not isinstance(reply.value, expected) or reply.value.change_id != msg.change_id:
                return fail(COMPONENT, "protocol", f"invalid {expected.__name__} receipt for change {msg.change_id}",
                            subject=str(proc), code="change.bad_receipt")
        return reply

    def _group_lost(self, run: _Run) -> bool:
        return run.lost.is_set() or any(s.state == "LOST" for s in self.sup.status())

    @staticmethod
    def _state_targets(run: _Run) -> set[tuple[ProcId, UnitId]]:
        req = {(r.unit, r.action) for r in run.cs.state}
        return ({(pa.proc, ua.unit) for pa in run.prepared for ua in pa.actions if (ua.unit, ua.action) in req}
                if req else set())

    def _superseded(self, run: _Run) -> set[tuple[ProcId, UnitId]]:
        gone = set(run.plan.stop) | set(run.restarted) | {pa.proc for pa in run.plan.procs if pa.restart is not None}
        removed = {(pa.proc, uid) for pa in run.prepared if pa.reload for uid in pa.reload.units_to_remove}
        return {k for k in self._unpersisted if k[0] in gone or k in removed}

    async def _await_or_loss(
        self, run: _Run, calls: list[tuple[ProcId, Awaitable[Result[msgspec.Struct]]]], *, fail_fast: bool = False,
    ) -> dict[ProcId, Result[msgspec.Struct]] | None:
        pending = {asyncio.ensure_future(c): proc for proc, c in calls}
        lost = asyncio.create_task(run.lost.wait())
        replies: dict[ProcId, Result[msgspec.Struct]] = {}
        try:
            while pending:
                await asyncio.wait([lost, *pending], return_when=asyncio.FIRST_COMPLETED)
                if self._group_lost(run):
                    return None
                for task in list(pending):
                    if task.done():
                        proc = pending.pop(task)
                        answer: Result[msgspec.Struct] = (
                            fail(COMPONENT, "rpc", "participant call cancelled",
                                 subject=str(proc), code="change.call_cancelled")
                            if task.cancelled() else task.result()
                        )
                        if fail_fast and isinstance(answer, Failed):
                            raise _Abort(answer.diagnostics)
                        replies[proc] = answer
            return None if self._group_lost(run) else replies
        finally:
            lost.cancel()
            for task in pending:
                task.cancel()
            await asyncio.gather(lost, *pending, return_exceptions=True)

    async def _gather(self, calls: list[tuple[ProcId, Awaitable[Result[msgspec.Struct]]]]
                      ) -> dict[ProcId, msgspec.Struct]:
        run = self._running
        if run is not None and run.grouped:
            replies = await self._await_or_loss(run, calls, fail_fast=True)
            if replies is None:
                raise _Abort([diag(COMPONENT, "group", "participant lost", code="change.group_lost")])
            return {p: r.unwrap() for p, r in replies.items()}
        results = await asyncio.gather(*(c for _, c in calls))
        errors = [d for r in results if isinstance(r, Failed) for d in r.diagnostics]
        if errors:
            raise _Abort(errors)
        return {p: r.unwrap() for (p, _), r in zip(calls, results, strict=True)}

    def _hosts(self, run: _Run) -> set[HostId]:
        hosts = {p.proc.host for p in run.plan.procs} | {p.proc.host for p in run.plan.spawn}
        return hosts

    # ---------------------------------------------------------------- phases

    def _participant_build_steps(self, pa: ProcActions) -> list[tuple[UnitId, str]]:
        """Units whose ``[unit] build`` step ``pa`` will execute during prepare."""
        rec = self.sup.procs.get(pa.proc)
        has_units = bool(rec.units) if rec is not None else False
        specs = [
            *(pa.reload.units_to_reload if pa.reload else []),
            *(pa.reload.units_to_add if pa.reload else []),
            *(pa.stage if has_units else []),
        ]
        return list(dict.fromkeys((s.id, s.manifest.unit.build) for s in specs if s.manifest.unit.build))

    def _build_group_key(self, proc: ProcId) -> tuple[Any, ...]:
        """Two participants share a build group iff they run on the same host with identical role,
        platform, build-relevant environment, and target device architecture."""
        rec = self.sup.procs.get(proc)
        if rec is None or rec.checkin is None:
            return (proc,)
        spec = rec.spec
        env_items = tuple(sorted((k, v) for k, v in spec.env.items()
                                 if k not in ("CUDA_VISIBLE_DEVICES", RENDEZVOUS_GEN_ENV)))
        return (
            proc.host,
            proc.role,
            spec.platform,
            tuple(sorted(spec.platform_options.items())),
            env_items,
            rec.checkin.device_arch,
        )

    def _plan_prepare_waves(
        self, participants: list[ProcActions],
    ) -> tuple[list[tuple[ProcActions, list[UnitId]]], list[tuple[ProcActions, list[UnitId]]]]:
        """Deduplicate identical ``[unit] build`` steps per build group.

        Wave 1 includes all elected builders and participants without build steps. Wave 2 includes
        peers whose build steps are completely covered by Wave 1 builders, so prebuilt artifacts are
        already on disk before Wave 2 runs any staging or prepare actions.
        """
        claimed: set[tuple[tuple[Any, ...], UnitId, str]] = set()
        wave1: list[tuple[ProcActions, list[UnitId]]] = []
        wave2: list[tuple[ProcActions, list[UnitId]]] = []
        for pa in participants:
            steps = self._participant_build_steps(pa)
            if not steps:
                wave1.append((pa, []))
                continue
            group = self._build_group_key(pa.proc)
            keys = [(group, uid, entry) for uid, entry in steps]
            if all(k in claimed for k in keys):
                wave2.append((pa, [uid for uid, _ in steps]))
            else:
                claimed.update(keys)
                wave1.append((pa, []))
        return wave1, wave2

    async def _prepare(self, run: _Run, manifest: IdentityManifest) -> None:
        hosts = sorted(self._hosts(run))
        mats = await asyncio.gather(*(self.sup.materialize(h, run.identity, manifest.files) for h in hosts))
        errors = [d for m in mats if isinstance(m, Failed) for d in m.diagnostics]
        if errors:
            raise _Abort(errors)
        participants = run.plan.participants()
        wave1, wave2 = self._plan_prepare_waves(participants)
        deadline = time.monotonic() + self.tun.prepare_timeout_s
        if not wave1 and self.faults.take("vanish_during_prepare"):
            self.faults.silence(run.id)
            await self.faults.send_then_vanish([])
            raise _Vanish("prepare")
        for idx, wave in enumerate((wave1, wave2)):
            if not wave:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                msg = ("prepare deadline expired before delegated peers prepared" if idx > 0
                       else "prepare deadline expired")
                raise _Abort([diag(COMPONENT, "prepare", msg, code="change.prepare_timeout")])
            run.asked.extend(pa for pa, _ in wave)
            calls = [self._call(pa.proc, Prepare(run.id, run.identity, pa, self.tun.coordinator_timeout_s,
                                                 skip_builds=skip),
                                timeout=remaining) for pa, skip in wave]
            if idx == 0 and self.faults.take("vanish_during_prepare"):
                self.faults.silence(run.id)
                await self.faults.send_then_vanish(calls)
                raise _Vanish("prepare")
            replies = await self._gather([(pa.proc, call) for (pa, _), call in zip(wave, calls, strict=True)])
            for pa, _ in wave:
                reply = replies[pa.proc]
                if not isinstance(reply, Prepared) or reply.change_id != run.id:
                    raise _Abort([diag(COMPONENT, "prepare", "invalid preparation receipt",
                                       code="change.bad_prepare")])
                run.prepared.append(pa)
                run.diags += reply.diagnostics
        if run.plan.control is not None:
            if self.local is None:
                raise _Abort([diag(COMPONENT, "prepare", "the plan changes the control plane, which has no "
                                   "local participant here", code="change.no_control_plane")])
            local = await self.local.prepare(run.id, run.identity, run.plan.control, manifest.files)
            if isinstance(local, Failed):
                raise _Abort(local.diagnostics)
        run.lap("prepare")

    async def _pause(self, run: _Run) -> None:
        drain_timeout = run.plan.drain_timeout_s if run.plan.drain_timeout_s is not None else self.tun.drain_timeout_s
        draining = [pa for pa in run.prepared if pa.drain]
        if draining:
            drained = await self._gather([
                (pa.proc, self._call(pa.proc, Drain(run.id, drain_timeout),
                                     timeout=drain_timeout + self.sup.tun.rpc_timeout_s))
                for pa in draining])
            for d in drained.values():
                if isinstance(d, Drained):
                    for outcome, n in d.outcomes.items():
                        run.drain_outcomes[outcome] = run.drain_outcomes.get(outcome, 0) + n
            run.lap("drain")
        leaders = [pa for pa in run.prepared if pa.leads_epochs]
        followers = [pa for pa in run.prepared if not pa.leads_epochs]
        paused = await self._gather([(pa.proc, self._call(pa.proc, Pause(run.id, None))) for pa in leaders])
        epochs = [p.epoch for p in paused.values() if isinstance(p, Paused) and p.epoch is not None]
        run.epoch = max(epochs, default=None)
        paused.update(await self._gather([(pa.proc, self._call(pa.proc, Pause(run.id, run.epoch))) for pa in followers]))
        if any(pa.collective for pa in run.prepared):
            self._check_ready(run, paused)
        run.lap("pause")

    def _check_ready(self, run: _Run, paused: dict[ProcId, msgspec.Struct]) -> None:
        topo = run.old_topology
        assert topo is not None
        roles = {a.proc.role for a in run.prepared if a.collective}
        for role in sorted(roles):
            members = [a for a in run.prepared if a.collective and a.proc.role == role]
            keys: set[tuple[int | None, str]] = set()
            for a in members:
                receipt = paused.get(a.proc)
                peer = self.sup.checkin_of(a.proc)
                if (not isinstance(receipt, Paused) or receipt.change_id != run.id or peer is None
                        or receipt.incarnation != peer.incarnation or receipt.key != execution_key(run.identity, a)):
                    raise _Abort([diag(COMPONENT, "pause", "stale readiness receipt", subject=str(a.proc),
                                       code="change.stale_ready")])
                run.ready[a.proc] = receipt
                keys.add((receipt.epoch, receipt.key))
            if len(keys) != 1 or {a.proc.index for a in members} != set(range(topo.mesh.size)):
                raise _Abort([diag(COMPONENT, "pause", "incomplete ranks or divergent epoch, actions or graph buckets",
                                   subject=role, code="change.group_mismatch")])
        self.log.event(run.id, "group_ready", {str(p): msgspec.to_builtins(r) for p, r in run.ready.items()})

    async def _execute(self, run: _Run, manifest: IdentityManifest) -> None:
        run.executing = True
        executed = await self._gather([(pa.proc, self._call(pa.proc, Execute(run.id, run.ready.get(pa.proc)),
                                                            timeout=self.tun.execute_timeout_s))
                                       for pa in run.prepared])
        for proc, e in executed.items():
            if isinstance(e, Executed):
                run.diags += e.diagnostics
                if e.report is not None:
                    run.reports[str(proc)] = e.report
        topo = run.plan.topology or self.sup.topology
        for proc in run.plan.stop:
            if (rec := self.sup.procs.get(proc)) is not None and rec.spec.plan.collective:
                run.retiring_group = True
            r = await self.sup.stop(proc)
            if isinstance(r, Failed):
                self.recovery_required = True
                raise _Abort(r.diagnostics)
            run.stopped.append(proc)
        # The processes of one role start together, role after role: units of ranks that compute
        # together wait for each other while they load (a communication group's rendezvous).
        # Group restarts and spawns by role and stop old processes first so growth never deadlocks.
        by_role: dict[str, tuple[list[ProcessPlan], list[ProcessPlan]]] = {}
        for plan in (pa.restart for pa in run.plan.procs if pa.restart is not None):
            by_role.setdefault(plan.proc.role, ([], []))[0].append(plan)
        for plan in run.plan.spawn:
            by_role.setdefault(plan.proc.role, ([], []))[1].append(plan)
        for role in sorted(by_role):
            assert topo is not None
            role_restarts, role_spawns = by_role[role]
            env = self._launch_env()
            if role_restarts:
                if any((rec := self.sup.procs.get(plan.proc)) is not None and rec.spec.plan.collective
                       for plan in role_restarts):
                    run.retiring_group = True
                run.restarted += [plan.proc for plan in role_restarts]
                stops = await asyncio.gather(*(self.sup.stop_for_relaunch(plan.proc) for plan in role_restarts))
                errors = [d for r in stops if isinstance(r, Failed) for d in r.diagnostics]
                if errors:
                    raise _Abort(errors)
            run.spawned += [plan.proc for plan in role_spawns]
            await self._started(self.sup.launch(plan, run.identity, topo, start_paused=True, env=env)
                                for plan in (*role_restarts, *role_spawns))
        if run.plan.topology is not None:
            self.sup.topology = run.plan.topology
        if run.plan.control is not None and self.local is not None:
            local = self.local.execute(run.id)
            if isinstance(local, Failed):
                raise _Abort(local.diagnostics)
        run.lap("execute")

    def _launch_env(self) -> dict[str, str]:
        self._launch_gen += 1
        return {RENDEZVOUS_GEN_ENV: f"{self._launch_id}-{self._launch_gen}"}

    @staticmethod
    async def _started(starts: Iterable[Awaitable[Result[None]]]) -> None:
        pending = [asyncio.ensure_future(start) for start in starts]
        try:
            for completed in asyncio.as_completed(pending):
                r = await completed
                if isinstance(r, Failed):
                    raise _Abort(r.diagnostics)
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def _confirm(self, run: _Run, procs: list[ProcId], *, resume: bool,
                       deadline: float) -> tuple[list[Diagnostic], dict[ProcId, Resumed]]:
        """Commit (or Resume) until every process confirms, within the attempts and the deadline.
        Returns what is still unconfirmed, and the ``Resumed`` acknowledgements."""
        pending = list(procs)
        phase = "resume" if resume else "commit"
        resumed: dict[ProcId, Resumed] = {}

        async def call(proc: ProcId, msg: msgspec.Struct) -> Result[msgspec.Struct]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return fail(COMPONENT, phase, "confirmation deadline expired", code="change.commit_ack_timeout")
            try:
                return await asyncio.wait_for(
                    self._call(proc, msg, timeout=min(remaining, self.sup.tun.rpc_timeout_s)), remaining)
            except TimeoutError:
                return fail(COMPONENT, phase, "confirmation deadline expired", code="change.commit_ack_timeout")

        for attempt in range(self.tun.commit_attempts):
            if run.grouped and self._group_lost(run):
                return [diag(COMPONENT, "group", "participant lost", code="change.group_lost")], resumed
            if not pending:
                return [], resumed
            if time.monotonic() >= deadline:
                break
            msg = Resume(run.id, run.identity, run.epoch) if resume else Commit(run.id)
            if run.grouped:
                replies = await self._await_or_loss(run, [(p, call(p, msg)) for p in pending])
                if replies is None:
                    return [diag(COMPONENT, "group", "participant lost", code="change.group_lost")], resumed
                results: list[Result[msgspec.Struct]] = [replies[p] for p in pending]
            else:
                results = await asyncio.gather(*(call(p, msg) for p in pending))
            retry: list[ProcId] = []
            for p, r in zip(pending, results, strict=True):
                ack = r.value if isinstance(r, Ok) else None
                valid = (isinstance(ack, Resumed) and not ack.rolled_back) if resume else isinstance(ack, Committed)
                if not valid or not isinstance(ack, (Committed, Resumed)) \
                        or ack.change_id != run.id or ack.identity != run.identity:
                    retry.append(p)
                    detail: dict[str, Any] = {"proc": str(p), "attempt": attempt + 1}
                    if isinstance(r, Failed):
                        detail["errors"] = [d.code for d in r.diagnostics]
                    self.log.event(run.id, f"{phase}_unacknowledged", detail)
                elif isinstance(ack, Resumed):
                    resumed[p] = ack
            pending = retry
            if pending and attempt + 1 < self.tun.commit_attempts:
                delay = min(self.tun.commit_retry_interval_s, max(0.0, deadline - time.monotonic()))
                if run.grouped:
                    try:
                        await asyncio.wait_for(run.lost.wait(), delay)
                    except TimeoutError:
                        pass
                else:
                    await asyncio.sleep(delay)
        if run.grouped and self._group_lost(run):
            return [diag(COMPONENT, "group", "participant lost", code="change.group_lost")], resumed
        return [diag(COMPONENT, phase,
                     f"{phase} not confirmed for committed identity {run.identity}; restart the engine",
                     subject=str(p), code=f"change.{phase}_unacknowledged") for p in pending], resumed

    def _resume_order(self, run: _Run, procs: list[ProcId]) -> list[list[ProcId]]:
        if not run.grouped:
            return [procs]
        topo = self.sup.topology
        assert topo is not None
        ranks = {r.name for r in topo.roles if r.per_rank}
        return [[p for p in procs if (p.role in ranks) == group] for group in (True, False)]

    async def _commit(self, run: _Run) -> tuple[ChangeStatus, list[Diagnostic]]:
        self.recovery_required = True
        self.log.decide(run.id, "commit")  # QueryDecision must see the same durable decision.
        if run.plan.control is not None and self.local is not None:
            self.local.commit(run.id)
        self.log.event(run.id, "commit_decided", {"identity": run.identity,
                       "participants": [str(pa.proc) for pa in run.prepared]})
        if self.faults.take("delay_commit"):
            await self.faults.hold(2 * self.tun.coordinator_timeout_s)
        for proc in run.stopped:  # decided: they are not coming back
            self.sup.forget(proc)
        deadline = time.monotonic() + self.tun.commit_ack_timeout_s
        errors, _ = await self._confirm(run, [pa.proc for pa in run.prepared], resume=False, deadline=deadline)
        if not errors:
            for pa in run.prepared:
                self.sup.committed(pa.proc, run.identity, pa.plan_after)
            for proc in [*run.restarted, *run.spawned]:
                self.sup.committed(proc, run.identity, None)
            participants = [pa.proc for pa in run.prepared] + run.restarted + run.spawned
            for wave in self._resume_order(run, participants):
                errors, resumed = await self._confirm(run, wave, resume=True, deadline=deadline)
                for proc, ack in resumed.items():
                    self.sup.uses_snapshots(proc, ack.snapshots)
                    self.sup.runs_units(proc, ack.units)
                if errors:
                    break
        run.lap("commit")
        if not errors and run.grouped and self._group_lost(run):
            errors = [diag(COMPONENT, "group", "participant lost", code="change.group_lost")]
        if errors and run.grouped:
            self.log.event(run.id, "confirmation_failed", {"errors": msgspec.to_builtins(errors)})
            recovery = await self._rebuild(run)
            if not self.recovery_required:
                return "committed", recovery
            errors += recovery
        if errors:  # never infer that a lost process has stopped serving
            if not any(d.code == "change.recovery_required" for d in errors):
                who = ", ".join(sorted({d.subject for d in errors if d.subject})) or "the group"
                errors.append(diag(
                    COMPONENT, "commit", f"decided to commit identity {run.identity}, but {who} did "
                    "not confirm it; the engine needs recovery and refuses further changes until then",
                    code="change.recovery_required", hint="restart the engine (v0 has no online recovery yet)"))
            return "failed", errors
        self.recovery_required = False
        return "committed", []

    async def _rebuild(self, run: _Run) -> list[Diagnostic]:
        """Fence the whole serving topology, including cached IPC endpoints. No worker-side undo."""
        self.recovery_required = True
        decision = self.log.decision(run.id)
        assert decision is not None
        target = run.identity if decision == "commit" else self.identity
        self.log.event(run.id, "group_revoked", {"decision": decision, "target": target})
        lost_state = (bool((self._unpersisted - self._superseded(run)) | self._state_targets(run))
                      if decision == "commit" else bool(self._unpersisted))
        try:
            if lost_state:
                raise _Abort([diag(COMPONENT, "recovery",
                                   "cannot rebuild from cold manifest without losing committed state-only changes",
                                   code="change.state_lost_on_rebuild")])
            errors = await self.sup.terminate_all()
            if errors:
                raise _Abort(errors)
            for status in self.sup.status():
                self.sup.forget(status.proc)
            run.lost.clear()
            snapshot = self.log.manifest(target)
            if snapshot is None or snapshot.topology is None:
                raise _Abort([diag(COMPONENT, "recovery", "no durable snapshot", code="change.no_snapshot")])
            topo = self.sup.topology = snapshot.topology
            plan = await self.planner.plan(PlanInput(ChangeSet(target, source="startup"), target,
                                                     IdentityManifest(), snapshot, []))
            if isinstance(plan, Failed):
                raise _Abort(plan.diagnostics)
            starts = plan.value.spawn
            for host in topo.hosts:
                materialized = await self.sup.materialize(host.id, target, snapshot.files)
                if isinstance(materialized, Failed):
                    raise _Abort(materialized.diagnostics)
            env = self._launch_env()
            await self._started(self.sup.launch(s, target, topo, start_paused=True, env=env) for s in starts)
            reports = await self._gather([(s.proc, self._call(s.proc, Status())) for s in starts])
            for spec in starts:
                r = reports[spec.proc]
                if (not isinstance(r, ProcStatusReport) or r.identity != target or not r.paused or r.epoch is not None
                        or {u.unit for u in r.units if u.state == InstanceState.ACTIVE} != {s.id for s in spec.units}):
                    raise _Abort([diag(COMPONENT, "recovery", "replacement failed readiness check",
                                       subject=str(spec.proc), code="change.replacement_not_ready")])
            # New processes have checked in from the same cold snapshot. Reopen ingress last.
            for procs in self._resume_order(run, [s.proc for s in starts]):
                replies = await self._gather([(p, self._call(p, Resume(run.id, target))) for p in procs])
                for p, ack in replies.items():
                    if (not isinstance(ack, Resumed) or ack.change_id != run.id or ack.rolled_back
                            or ack.identity != target):
                        raise _Abort([diag(COMPONENT, "recovery", "wrong restart receipt", subject=str(p),
                                           code="change.replacement_not_ready")])
                    self.sup.committed(p, target, None)
            if self._group_lost(run):
                raise _Abort([diag(COMPONENT, "group", "participant lost", code="change.group_lost")])
            run.restarted = [s.proc for s in starts]
            self.log.event(run.id, "group_restored", {"target": target, "pids": {
                str(p): self.sup.local_pid(p) for p in run.restarted}})
            self.recovery_required = False
            return [diag(COMPONENT, "recovery", f"all processes rebuilt from {target} after {decision}",
                         code="change.group_restored", severity="warning")]
        except _Abort as exc:
            cleanup = await self.sup.terminate_all()
            self.fatal.set()
            return [*exc.diags, *cleanup, diag(COMPONENT, "recovery", "replacement fenced",
                                               code="change.recovery_required")]

    async def _finish_abort(self, run: _Run, out: list[Diagnostic], control_failed: bool) -> list[Diagnostic]:
        if self.recovery_required and run.grouped and self.identity != EMPTY:
            if control_failed:
                out += await self.sup.terminate_all()
                self.fatal.set()
            else:
                out += await self._rebuild(run)
        if self.recovery_required and not any(d.code == "change.recovery_required" for d in out):
            out.append(diag(COMPONENT, "abort", "rollback or process stop is unconfirmed; restart the engine",
                            code="change.recovery_required"))
        run.lap("abort")
        return out

    async def _abort(self, run: _Run) -> list[Diagnostic]:
        self.log.decide(run.id, "abort")  # before any Abort leaves
        out: list[Diagnostic] = []
        control_failed = False
        if run.plan.control is not None and self.local is not None:
            local = self.local.abort(run.id)
            if any(d.severity == "error" for d in local):  # the old control-plane units are not all back
                control_failed = True
                self.recovery_required = True
            out += local
        if run.grouped and self.identity != EMPTY and (run.executing or self._group_lost(run)):
            # No Abort RPC into a communicator which may already be stuck in a collective.
            self.recovery_required = True
            return await self._finish_abort(run, out, control_failed)
        if self.faults.take("skip_abort"):
            self.recovery_required = True
            out.append(diag(COMPONENT, "abort", "Abort not sent (injected)", code="change.injected_fault"))
        else:
            # After Execute, a participant reads Abort once its Execute is done, then reloads back.
            wait = self.tun.execute_timeout_s if run.executing else None
            if run.grouped and self.identity != EMPTY:
                replies = await self._await_or_loss(
                    run, [(pa.proc, self._call(pa.proc, Abort(run.id), timeout=wait)) for pa in run.asked])
                pairs = [] if replies is None else [(pa, replies[pa.proc]) for pa in run.asked]
            else:
                results = await asyncio.gather(*(self._call(pa.proc, Abort(run.id), timeout=wait) for pa in run.asked))
                pairs = list(zip(run.asked, results, strict=True))
            for pa, r in pairs:
                if isinstance(r, Ok) and isinstance(r.value, Resumed) \
                        and r.value.change_id == run.id and r.value.rolled_back:
                    self.sup.uses_snapshots(pa.proc, r.value.snapshots)
                    self.sup.runs_units(pa.proc, r.value.units)
                else:
                    self.recovery_required = True
                    if isinstance(r, Failed):
                        out += r.diagnostics
                    out.append(diag(COMPONENT, "abort", f"rollback not confirmed: {r}", subject=str(pa.proc),
                                    code="change.abort_unacknowledged",
                                    hint="the participant asks for the decision when its lease runs out"))
        for proc in run.spawned:
            r = await self.sup.stop(proc)
            if isinstance(r, Failed):
                self.recovery_required = True
                out += r.diagnostics
            else:
                self.sup.forget(proc)
        unpersisted = {p for p, _ in self._unpersisted}
        for proc in run.restarted:
            if proc in unpersisted:
                self.recovery_required = True
                r = await self.sup.stop(proc)
                out += [*(r.diagnostics if isinstance(r, Failed) else []), diag(
                    COMPONENT, "abort",
                    "cannot restore process from cold spec without losing committed state-only changes",
                    subject=str(proc), code="change.state_lost_on_rebuild")]
                continue
            r = await self.sup.relaunch_previous(proc, epoch=run.epoch)
            if isinstance(r, Failed):
                self.recovery_required = True
                out += r.diagnostics
        for proc in run.stopped:  # their state is gone; they come back from the spec they had
            if proc in unpersisted:
                self.recovery_required = True
                out.append(diag(
                    COMPONENT, "abort",
                    "cannot restore stopped process from cold spec without losing committed state-only changes",
                    subject=str(proc), code="change.state_lost_on_rebuild"))
                continue
            r = await self.sup.restart([proc], epoch=run.epoch)
            if isinstance(r, Failed):
                self.recovery_required = True
            out += r.diagnostics if isinstance(r, Failed) else [diag(
                COMPONENT, "abort", "was stopped by the change; started again", subject=str(proc),
                code="change.restarted_after_abort", severity="info")]
        if run.plan.topology is not None:
            self.sup.topology = run.old_topology
        if run.grouped and self.identity != EMPTY and self._group_lost(run):
            self.recovery_required = True
            if not any(d.code == "change.group_lost" for d in out):
                out.append(diag(COMPONENT, "abort", "participant lost during abort", code="change.group_lost"))
        return await self._finish_abort(run, out, control_failed)

    # ------------------------------------------------------------ retention

    def prune_blobs(self, limit: int | None = None) -> int:
        """Blob retention (§5.1): keeps the current identity, the one being prepared, the
        ``change.blob_retention`` most recent ones, the contents of queued changes, and
        every blob younger than ``change.blob_grace_s``. Deletes at most ``limit`` blobs;
        returns how many it deleted."""
        keep = [self.identity, *([self._running.identity] if self._running else [])]
        queued = {h for item in self.queue.items() for h in _blobs_of(item.cs)}
        return self.log.prune(keep, self.tun.blob_retention, queued, grace_s=self.tun.blob_grace_s, limit=limit)

    async def prune_if_due(self) -> int:
        """Retention between changes, without holding up the control plane: at most every
        ``change.blob_prune_interval_s``, in batches of ``change.blob_prune_batch`` with the event
        loop free in between (RPCs and heartbeats go on). A queued change goes first; the rest
        is pruned after it. Each batch decides afresh what to keep."""
        if time.monotonic() < self._prune_due_at:
            return 0
        removed = 0
        while True:
            n = self.prune_blobs(limit=self.tun.blob_prune_batch)
            removed += n
            if n < self.tun.blob_prune_batch:
                self._prune_due_at = time.monotonic() + self.tun.blob_prune_interval_s
                return removed
            await asyncio.sleep(0)
            if len(self.queue):
                return removed  # still due: the next pass carries on

    # ------------------------------------------------------------- startup

    async def startup(self, files: dict[str, str], topology: Topology, *, config: dict[str, object] | None = None
                      ) -> ChangeResult:
        """From the empty system to an identity: also a change (modules.html scenario ②)."""
        return await self.submit(ChangeSet(base=EMPTY, files=dict(files), config=dict(config or {}),
                                           topology=topology, source="startup"))

