#!/usr/bin/env python3
"""Run bounded TLC checks; reject timeouts, syntax errors and unexpected failures."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any
import urllib.request

ROOT = Path(__file__).resolve().parent
VERSION = "1.7.4"
JAR_SHA256 = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
URL = f"https://github.com/tlaplus/tlaplus/releases/download/v{VERSION}/tla2tools.jar"
TX_INVARIANTS = ["TypeOK", "DrainBarrier", "DurableBeforeCommit", "CommitCompatible", "CommitBarrier", "StopEvidence",
                 "RollbackPaused", "FailureFreezes", "HonestCommit", "HonestAbort"]
PEER_INVARIANTS = ["TypeOK", "ClosedNotActive", "RollbackPaused", "ServingMatchesEffect", "CommitHasEffect",
                   "AtMostOnceExecute", "AtMostOnceAbort", "CommitFence"]
SEQUENCE_INVARIANTS = ["TypeOK", "ReceiptHasEvidence", "NoClosedReactivation", "CompletedFirstNotReopened", "NewTransactionPreserved",
                       "FailedFirstBlocksSecond", "RollbackPaused", "ServingMatchesEffect", "CommitBarrier",
                       "ExecutedEvidence", "HonestSecondCommit"]
COLLECTIVE_INVARIANTS = ["TypeOK", "ReadyBarrier", "FreshBarrier", "FatalFenced", "NoCollectiveRollback", "ReleaseBarrier",
                         "FencedReplacement", "ValidatedBeforeOpen", "DurableOutcome"]
INCARNATION_INVARIANTS = ["TypeOK", "SingleLiveProcess", "EveryLiveProcessTracked", "NoStaleStopKillsSuccessor",
                         "NoStaleReportChangesSuccessor", "GenerationNeverGoesBack", "RunningReportMatchesGeneration"]


def cases() -> list[dict[str, Any]]:
    tx = {"Peers": "{1, 2}", "RemoveOld": "FALSE", "LostStop": "FALSE", "RollbackFails": "{}", "Bug": '"None"'}
    peer = {"Txns": "{1, 2}", "ExecuteFails": "FALSE", "AbortFails": "FALSE", "CommitFails": "FALSE", "Bug": '"None"'}
    out = []

    def add(name, module, constants, overrides=None, expected=None):
        out.append({"name": name, "module": module, "constants": {**constants, **(overrides or {})},
                    "invariants": {"Transaction": TX_INVARIANTS, "Participant": PEER_INVARIANTS,
                                   "SequentialTransactions": SEQUENCE_INVARIANTS,
                                   "Collective": COLLECTIVE_INVARIANTS,
                                   "Incarnation": INCARNATION_INVARIANTS}[module],
                    "properties": ["Terminates"] if not expected and module in
                                  ("Transaction", "SequentialTransactions", "Collective") else [],
                    "expected": expected})

    add("transaction", "Transaction", tx)
    add("transaction-stop", "Transaction", tx, {"RemoveOld": "TRUE"})
    add("transaction-lost", "Transaction", tx, {"RemoveOld": "TRUE", "LostStop": "TRUE"})
    add("transaction-rollback", "Transaction", tx, {"RollbackFails": "{2}"})
    add("participant", "Participant", peer)
    add("participant-execute-fails", "Participant", peer, {"ExecuteFails": "TRUE"})
    add("participant-abort-fails", "Participant", peer, {"AbortFails": "TRUE"})
    add("participant-both-fail", "Participant", peer, {"ExecuteFails": "TRUE", "AbortFails": "TRUE"})
    add("participant-commit-fails", "Participant", peer, {"CommitFails": "TRUE"})
    for bug, invariant, extra in [
        ("EarlyResume", "CommitBarrier", {}),
        ("SkipDrain", "DrainBarrier", {}),
        ("LostIsStopped", "StopEvidence", {"RemoveOld": "TRUE", "LostStop": "TRUE"}),
        ("SwallowRollback", "RollbackPaused", {"RollbackFails": "{2}"}),
        ("NoFreeze", "FailureFreezes", {}),
        ("VolatileDecision", "DurableBeforeCommit", {}),
        ("UnilateralRollback", "CommitCompatible", {}),
    ]:
        add("mutant-" + bug, "Transaction", tx, {**extra, "Bug": json.dumps(bug)}, invariant)
    for bug, invariant, extra in [
        ("ForgetAbort", "ClosedNotActive", {}),
        ("UndoCommit", "CommitFence", {"CommitFails": "TRUE"}),
        ("RearmUndone", "AtMostOnceExecute", {"ExecuteFails": "TRUE"}),
        ("ResumeFailedUndo", "RollbackPaused", {"AbortFails": "TRUE"}),
    ]:
        add("mutant-" + bug, "Participant", peer, {**extra, "Bug": json.dumps(bug)}, invariant)
    for invariant in ["NeverCommit", "NeverAbort", "NeverRecovery"]:
        add("witness-" + invariant, "Transaction", tx, expected=invariant)
    for invariant, extra in [("NeverCommitted", {}), ("NeverExecutedAbort", {}),
                              ("NeverTwoCommits", {}), ("NeverCrossAbort", {}),
                              ("NeverUndoFailure", {"AbortFails": "TRUE"}), ("NeverFenced", {"CommitFails": "TRUE"})]:
        add("witness-" + invariant, "Participant", peer, extra, invariant)
    sequence = {"Peers": "{1, 2}", "RollbackFails": "{}", "RestartPeers": "FALSE", "FirstCommits": "FALSE", "Bug": '"None"'}
    add("sequence", "SequentialTransactions", sequence)
    add("sequence-rollback-fails", "SequentialTransactions", sequence, {"RollbackFails": "{2}"})
    add("sequence-restart", "SequentialTransactions", sequence, {"RestartPeers": "TRUE"})
    add("sequence-commit", "SequentialTransactions", sequence, {"FirstCommits": "TRUE", "RestartPeers": "TRUE"})
    for bug, invariant, extra in [
        ("OldAbortTouchesNew", "NewTransactionPreserved", {}),
        ("OldReceiptCountsForNew", "ReceiptHasEvidence", {}),
        ("IgnoreRecovery", "FailedFirstBlocksSecond", {"RollbackFails": "{2}"}),
        ("RouteAcrossIncarnation", "CompletedFirstNotReopened", {"RestartPeers": "TRUE"}),
    ]:
        add("mutant-" + bug, "SequentialTransactions", sequence, {**extra, "Bug": json.dumps(bug)}, invariant)
    for invariant, extra in [("NeverSecondCommit", {}), ("NeverLateThenCommit", {}),
                              ("NeverRestartThenCommit", {"RestartPeers": "TRUE"}),
                              ("NeverConsecutiveCommits", {"FirstCommits": "TRUE"}),
                              ("NeverFailedRollback", {"RollbackFails": "{2}"})]:
        add("witness-" + invariant, "SequentialTransactions", sequence, extra, invariant)
    incarnation = {"Bug": '"None"'}
    add("incarnation", "Incarnation", incarnation)
    for bug, invariant in [("NoLifecycleLock", "SingleLiveProcess"),
                           ("IgnoreStopGeneration", "NoStaleStopKillsSuccessor"),
                           ("AcceptStaleReport", "NoStaleReportChangesSuccessor"),
                           ("AllowOlderSpawn", "GenerationNeverGoesBack")]:
        add("mutant-" + bug, "Incarnation", incarnation, {"Bug": json.dumps(bug)}, invariant)
    for invariant in ["NeverReplacementRunning", "NeverSurvivedStaleStop"]:
        add("witness-" + invariant, "Incarnation", incarnation, expected=invariant)
    group = {"Peers": "{1, 2}", "Bug": '"None"'}
    add("collective", "Collective", group)
    for bug, invariant in [("EarlyEnter", "ReadyBarrier"), ("CollectiveUndo", "NoCollectiveRollback"),
                           ("StaleReady", "FreshBarrier"),
                           ("EarlyFree", "ReleaseBarrier"), ("OverlapGroups", "FencedReplacement"),
                           ("EarlyOpen", "ValidatedBeforeOpen"), ("IgnoreDecision", "DurableOutcome")]:
        add("mutant-" + bug, "Collective", group, {"Bug": json.dumps(bug)}, invariant)
    for invariant in ["NeverLocalAbort", "NeverNormalCommit", "NeverRestoreOld", "NeverRestoreNew", "NeverFatal"]:
        add("witness-" + invariant, "Collective", group, expected=invariant)

    def suite(module: str, invariants: str, mutants: dict[str, str], witnesses: str, progress: str) -> None:
        """One exhaustive check and named negative/positive controls over the same transitions."""
        for name, bug, expected in [
            (module.lower(), "None", None),
            *(("mutant-" + b, b, prop) for b, prop in mutants.items()),
            *(("witness-" + inv, "None", inv) for inv in witnesses.split()),
        ]:
            temporal = expected in progress.split()
            # TLC 1.7.4 reports a temporal violation without its name. Isolate that property.
            properties = [expected] if temporal else [] if expected else progress.split()
            out.append({"name": name, "module": module, "constants": {"Bug": json.dumps(bug)},
                        "invariants": invariants.split(), "expected": expected, "properties": properties})

    suite("Imports", "Sound Minimal", {"OnlyNew": "Sound", "NoBuildRoot": "Sound", "DirectOnly": "Sound"},
          "NeverOldOnly NeverBuildOnly", "Terminates")
    suite("Impact", "Escalation Sound Least ExactActions",
          {"SinglePass": "Sound", "ReloadAll": "Least", "IgnoreBuild": "Sound",
           "DropRebuild": "ExactActions", "HotNative": "Escalation"},
          "NeverChain NeverRebuild", "Converges")
    suite("Staging", "Safe Maximal NoCollective",
          {"OneRound": "Safe", "WaitAll": "Maximal", "StageRank": "NoCollective"},
          "NeverCascade NeverTogether", "Converges")
    suite("Manifest", "Exclusive Resolvable Complete",
          {"AllowConflict": "Exclusive", "AllowCycle": "Resolvable", "RequireOptional": "Complete"},
          "NeverOptionalCycle NeverRejectedCycle", "Terminates")
    suite("Admission", "Priority Fresh",
          {"SkipFault": "Priority", "RunStale": "Fresh", "ResetCredit": "NoStarvation"},
          "NeverInterrupt NeverStale", "NoStarvation")
    suite("EpochPause", "CaughtUp Quiescent",
          {"SkipLag": "CaughtUp", "ForgetEpoch": "EventuallyPaused", "ForgetRestore": "EventuallyPaused"},
          "NeverIdlePause NeverBusyPause", "EventuallyPaused")
    suite("Lease", "Renewed InDoubt NoGroupUndo NoResume Durable",
          {"NoRenew": "Renewed", "PresumeAbort": "InDoubt", "UndoGroup": "NoGroupUndo", "OpenOnQuery": "NoResume"},
          "NeverQueryCommit NeverQueryAbort NeverUnknown NeverCrossedAbort", "Resolution")
    suite("DrainGate", "Empty Protected ForceOnly Open",
          {"IgnoreFlight": "Empty", "NoGate": "Protected", "KillWait": "ForceOnly", "LeakGate": "Open",
           "PrematurePause": "Empty"},
          "NeverRefuse NeverWait NeverForced NeverHeldAbort", "Reopens")
    suite("PrepareWaves", "Barrier LocalBuild AtMostOnce AllAsked Unanimous",
          {"CrossTarget": "LocalBuild", "DoubleBuild": "AtMostOnce", "EarlyDelegate": "Barrier",
           "UndoVotesOnly": "AllAsked"}, "NeverDelegated NeverPartialFirst NeverPartialSecond", "Finishes")
    suite("Mesh", "Fenced Preserved Ready",
          {"SplitBatch": "Rendezvous", "OverlapEpoch": "Fenced", "SkipRank": "Ready"},
          "NeverGrowth NeverShrink NeverInPlace NeverInPlaceGrowth", "Rendezvous")
    suite("ProcessRPC", "TypeOK Registered Truth Routing CheckInWins",
          {"LostHost": "Registered", "FutureIsStale": "Truth", "Revive": "Routing",
           "ClobberCheckIn": "CheckInWins", "StickStopping": "StopProgress"},
          "NeverExitWins NeverCheckInWins NeverRejoined NeverRace", "StopProgress")
    suite("Snapshots", "Counted KeepReaders KeepLaunch",
          {"BooleanPin": "Counted", "PruneSpawn": "KeepLaunch", "BusyGC": "KeepReaders"},
          "NeverShared NeverReclaimed", "Collectible")
    suite("Publication", "Exclusive Atomic Intact",
          {"TwoWriters": "Exclusive", "PublishEarly": "Atomic", "TrustDonor": "Intact", "AliasPath": "Intact"},
          "NeverReused NeverRetry NeverLinked", "Completes")
    suite("Retention", "Retained Marked Collected",
          {"LoseCandidate": "Retained", "StaleBatch": "Retained", "NoGrace": "Retained",
           "IgnoreArtifact": "Marked"}, "NeverQueued NeverPurged", "Completes")
    suite("UnitLifecycle", "TypeOK Priority Live Closure UsersFirst",
          {"CaptureFirst": "Priority", "FailedProvides": "Live", "StaticOnly": "Closure",
           "ProviderFirst": "UsersFirst"}, "NeverCascadeUnload NeverFailedLoad", "Settles")
    suite("Slices", "Published Complete Clean",
          {"FailedService": "Published", "PartialCommit": "Complete", "GhostReads": "Clean", "KeepModule": "Clean"},
          "NeverSuspend NeverSliceFail NeverAll", "Settled")
    suite("Config", "Invisible Atomic HookSnapshot Restored",
          {"PublishStage": "Invisible", "StagePartial": "Atomic", "TornHook": "HookSnapshot",
           "SkipUndoHook": "Restored"}, "NeverBoth NeverRollback", "Terminates")
    suite("Resources", "TransferSafe Retained Ordered Fence",
          {"ReleaseSuccessor": "TransferSafe", "FreeWinner": "Retained", "WrongOrder": "Ordered",
           "IgnoreClose": "Fence"}, "NeverHandoff NeverReverse NeverRetired NeverPinned", "Outcome")
    suite("Control", "ServicesReady Preserved Restored LocalFirst",
          {"SkipServices": "ServicesReady", "ForgetLocal": "Preserved", "ReverseFirst": "Restored",
           "RemoteFirst": "LocalFirst"}, "NeverControlCommit NeverControlRollback NeverControlFence", "Outcome")

    suite("ShmRing", "Bounded Queue Order NoLostTail Tag",
          {"FreeSkip": "Bounded", "WriterMovesTail": "Queue", "ExposeMark": "Order",
           "OldHead": "NoLostTail", "Retag": "Tag", "NoSplit": "Drained"},
          "NeverSplitPad NeverLateRead NeverPriorProducer NeverFullWrap", "Drained")
    suite("RingOwner", "Exclusive LivenessProof Fenced",
          {"ProcessLock": "LivenessProof", "StaleIsDead": "LivenessProof", "NoFlock": "Exclusive",
           "LateBeat": "Fenced", "StaleClose": "Fenced", "KeepLock": "Replacement"},
          "NeverRejectedBusy NeverCrashTakeover NeverBeatRacesClose", "Replacement")
    suite("TcpMux", "Ordered Fence Budget Exact Contiguous",
          {"OldFrame": "Ordered", "WallClock": "Fence", "CutIn": "Fence", "NoHoldLimit": "Budget",
           "KeepBroken": "Budget", "NewestFirst": "Exact"},
          "NeverOutOfOrderArrival NeverQuietTakeover NeverAtLimit NeverMuxBroken", "Delivered")
    suite("RpcWaiters", "DropSafe Accounting AtMostOnce",
          {"DropOnAny": "DropSafe", "LeakPending": "Accounting", "DoubleDeferred": "AtMostOnce",
           "DropPeerPending": "Accounting", "NoWake": "Returns"},
          "NeverShortTimeout NeverLateReply NeverDeferredTwice NeverPeerDropped", "Returns")
    suite("Reconnect", "Buried Handshake Connected",
          {"NoBurial": "Buried", "CountLookup": "Handshake", "NoCount": "Handshake",
           "EarlyWrite": "Connected", "NoRetry": "Reconnected"},
          "NeverFreshEndpoint NeverReconnectedSame", "Reconnected")
    suite("KernelLinks", "Fresh Direct Cell Independent",
          {"ForgetReader": "Fresh", "WatchSelectedOnly": "Fresh", "RevokePinned": "Independent",
           "FrozenSlot": "Direct", "IgnoreCell": "Cell", "SkipRelink": "Finished"},
          "NeverUpgrade NeverRebind NeverFallBack", "Finished")
    suite("Refit", "Sleeping SameAddress Atomic Logical Physical",
          {"RefitAsleep": "Sleeping", "MoveStorage": "SameAddress", "SkipDummyInt": "Atomic",
           "CommitPartial": "Atomic", "CountRollback": "Logical", "UndoFills": "Physical"},
          "NeverAbortPartial NeverAbortDummy NeverRefitCommit NeverRefitSleep", "Decided")
    suite("VirtualMapping", "Prefix Physical Aligned",
          {"OverMap": "Prefix", "ReserveOnly": "Prefix", "OddOffset": "Aligned", "RefundView": "Physical"},
          "NeverAliased NeverEmptyAtEnd NeverMappedAfterFree", "Done")
    suite("CapturePool", "Ready Ordered Pool",
          {"BeforeJoin": "Ready", "OutsideGuard": "Retires", "LoseReset": "Retires",
           "FreeBackingFirst": "Ordered", "PoolEarly": "Pool"},
          "NeverCaptureRetry NeverCaptureFailure NeverSharedPool", "Retires")
    suite("ArtifactBuild", "Exclusive Atomic Clean NoRebuild",
          {"ReplaceInode": "Exclusive", "NoSweep": "Clean", "PublicStage": "Atomic", "LoadStage": "Atomic",
           "BuildTwice": "NoRebuild", "KeepFlock": "Available"},
          "NeverShareLibrary NeverCrashStage NeverRebuildAfterCrash", "Available")
    suite("StopHold", "Stop Prefix Lossless Safe Flushed",
          {"ChunkOnly": "Stop", "EmitPrefix": "Safe", "ExposeStop": "Prefix", "HoldAtEnd": "Flushed"},
          "NeverStopJoined NeverPartialEnd NeverTwoHeld NeverFirstOfTwo", "Done")

    suite("Flights", "FIFO Barrier Held Paired NoResurrection FreshHome",
          {"SkipHead": "FIFO", "DiscardSurvivor": "Barrier", "ReapLost": "Held",
           "DoubleLoss": "Paired", "KeepLost": "NoResurrection", "StrandRank": "Drained"},
          "NeverHole NeverBothLost NeverResultsFirst NeverPlansFirst", "Drained")
    suite("Recovery", "Silent SameIdentity KeepUntilAdopt Reset",
          {"HangClient": "Silent", "WriteAfterFail": "Silent", "GiveUpEarly": "KeepUntilAdopt",
           "UndoFault": "SameIdentity", "StayFaulted": "Repair", "KeepDelta": "Reset",
           "SkipAdopt": "Reset", "StaleClient": "Silent"},
          "NeverRepaired NeverLateAfterAdopt NeverAbortedFault", "Repair")
    suite("Domains", "VoidMask Refusal SafeAnswer ResetBarrier Accounted",
          {"ForgetVoid": "VoidMask", "AcceptVoid": "SafeAnswer", "AdvanceStayed": "Accounted",
           "PlanOverFlight": "ResetBarrier", "NoFull": "Refusal"},
          "NeverPartial NeverAllVoid NeverLateVoid NeverCrossRefusal", "Settles")
    suite("Requests", "Bijection Terminal Protected StopCut Applied ValidCount Source Extent",
          {"SubmitFinished": "Terminal", "ForgetPending": "Bijection", "EagerReap": "Protected",
           "LengthFirst": "StopCut", "LateOutput": "StopCut", "DropCompute": "Applied",
           "BadAccept": "ValidCount", "BadPromptCount": "ValidCount", "HostToken": "Source",
           "ShortReserve": "Extent"},
          "NeverLateSample NeverTie NeverTwoCanceled NeverInvalid NeverWindow NeverZeroPrompt", "Reclaimed")
    suite("MatchMemo", "Coherent",
          {"MissInsert": "Coherent", "DeadMatch": "Coherent", "LocalPop": "Coherent"},
          "NeverDeepened NeverForgot", "Reused")
    suite("Pool", "Exclusive Conserved NoEarlyReturn",
          {"HighWater": "NoEarlyReturn", "DuplicateGrant": "Exclusive", "ForgetCancel": "Conserved",
           "ForgetRetry": "Returned"},
          "NeverReversed NeverRecycled NeverPoolRollback", "Returned")

    suite("CapacityGate", "TransferFence Reopened FreshReports Capacity CanServe NoStaleReject",
          {"IgnoreCache": "TransferFence", "AbortHeld": "Reopened", "KeepReports": "FreshReports",
           "InstallOld": "FreshReports", "BadCapacity": "Capacity", "RejectGrowth": "NoStaleReject",
           "SkipCapacity": "CanServe", "StuckCapacity": "Resumed"},
          "NeverCacheDrain NeverInvalidCapacity NeverOldCapacity NeverLateShrink NeverCacheAbort", "Resumed")
    suite("Rebase", "DrainFence ReplayOnly FullRetry Recovery",
          {"TrustOldPrefix": "ReplayOnly", "EarlyDrain": "DrainFence", "DeltaRetry": "FullRetry",
           "ForgetFault": "Recovery", "SkipAdoptFlight": "Recovery", "SkipRetry": "Completes"},
          "NeverFullSample NeverRebasedFault NeverNoRoom NeverDiscardedSample", "Completes")
    suite("Buckets", "Lockstep LocalRows NoPadding DraftWidth",
          {"HoldDecode": "LocalRows", "DropIdle": "Lockstep", "PadRows": "NoPadding", "LoseDraft": "DraftWidth"},
          "NeverParallelDecode NeverIdleBucket NeverMixedDomains", "Sent")

    suite("Tracking", "NoClash Current Fallback Exact",
          {"ShareDense": "NoClash", "CountMiss": "Current", "StalePrevious": "Fallback"},
          "NeverConsecutive NeverWide NeverMissThenWrite", "Retired")

    suite("PrefixLeases", "Covers PathLocks NodeLocks Leased",
          {"RegressAnchor": "Covers", "ForgetCopyUnlock": "NodeLocks", "PinOnce": "NodeLocks",
           "TakeLocked": "Leased", "NoBaseLock": "PathLocks", "NoBaseState": "NodeLocks",
            "EarlyClear": "Leased", "NeverClear": "Clears"},
          "NeverSplitLocks NeverDeferred NeverFinalUnpin NeverReloadState", "Clears")

    suite("WorkerQueue", "Depth FIFO Latched CapacityOnly Synchronized",
          {"ThirdSlot": "Depth", "ReadyFirst": "FIFO", "ClearLatch": "Latched", "Sentinel": "CapacityOnly",
           "EarlySync": "Synchronized", "StayBlocked": "Quiesced"},
          "NeverFollowerFirst NeverReconnectAtZero NeverWorkerBusyPause NeverSyncBacklog", "Quiesced")
    suite("BatchDelta", "Coherent Repaired Private NoOldToken",
          {"UncaughtApply": "Coherent", "UsePartial": "Repaired", "RowZero": "Private",
           "KeepLast": "NoOldToken", "DropResync": "Done"},
          "NeverHalfAssignment NeverFailedForward NeverRepairSuccess", "Done")
    suite("CommGroups", "Ordered Retained Unpublished Released",
          {"HandleFirst": "Ordered", "DestroyRestored": "Retained", "LeakWarmup": "Unpublished",
           "PublishEarlyGroup": "Released"},
          "NeverWarmFail NeverRestoredGroup NeverNewGroup", "Settled")

    suite("UploadSlots", "Both Pinned Isolated Off",
          {"IgnoreCopied": "Both", "IgnoreConsumed": "Both", "FreeRetired": "Pinned",
           "RearmPoison": "Isolated", "DropPoison": "Pinned", "SkipConsumeDrain": "Off",
           "StayArmed": "Settles"},
          "NeverCopyFirst NeverRetiredFailure NeverDisableRetired NeverWrapped NeverReaped", "Settles")

    suite("ReplayTicket", "Admitted Exact Identity",
          {"LeakVerify": "Exact", "KeepTicket": "Exact", "EqualNotSame": "Identity",
           "PublishFailed": "Exact", "PublishUnfinished": "Exact", "StaleReplay": "Admitted"},
          "NeverReusePrefill NeverExtendVerify NeverLateExtend NeverFailedVerify NeverVerifyIdle", "Finish")
    suite("DirtyTail", "Clean Sound Minimal",
          {"OldBound": "Sound", "OffByOne": "Clean", "SkipPositions": "Clean", "NoShrink": "Minimal"},
          "NeverPartialCopy NeverClearedIdle NeverGrown", "Done")

    suite("SpecBounds", "Ownership Bounds Tight Capacity",
          {"OptimisticLB": "Bounds", "ShortUB": "Tight", "HostOnly": "Capacity", "NoPages": "Capacity",
           "NoContext": "Capacity", "StaleCompletion": "Ownership", "OldEnvelope": "Bounds",
           "StallAccept": "Published"},
          "NeverExactPage NeverHostLag NeverSuperseded NeverThreePending NeverTightContext", "Published")
    suite("AcceptRing", "Physical Conserved Fresh Ordered",
          {"DepthOnly": "Physical", "LogicalSlot": "Physical", "DiscardA": "Conserved",
           "StaleLength": "Fresh", "LastFirst": "Ordered"},
          "NeverBlockedWrap NeverWrappedSlot NeverSupersedeTwo", "Complete")
    suite("HttpGate", "Exclusive Paused SentFirst",
          {"StatesFirst": "Exclusive", "CountLate": "Exclusive", "IgnoreBuilt": "Paused",
           "IgnoreGate": "Exclusive", "GeneratorOnly": "Drains", "TimeoutUnsent": "SentFirst"},
          "NeverGateHandoff NeverRefused NeverHeaderDrop NeverTimeoutDrop", "Drains")
    suite("SendLock", "Ownership Dropped Once",
          {"UnlockedSend": "Ownership", "PublishOutside": "Ownership", "NoAbort": "Dropped",
           "LoseGeneration": "Ownership"},
          "NeverCancelledBefore NeverCancelledAfter NeverExpiredSend", "Answered")
    return out


def tool(path: Path, bootstrap: bool) -> Path:
    if not path.exists():
        if not bootstrap:
            raise RuntimeError("TLC jar missing; run with --bootstrap or provide --jar")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != JAR_SHA256:
            raise RuntimeError("downloaded TLC jar checksum mismatch")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != JAR_SHA256:
        raise RuntimeError("TLC jar checksum mismatch; expected pinned v" + VERSION)
    return path.resolve()


def export_trace(stdout: str, path: Path) -> None:
    """Export TLC 1.7.4 traces and the observables used by replay.

    This is deliberately not a general TLA+ value parser. Besides scalars,
    expose small integer sets and the Participant event.
    """
    blocks = re.split(r"(?m)^State \d+:.*\n", stdout)[1:]
    if not blocks:
        raise RuntimeError("TLC reported a violation without a state trace")
    states = []
    for block in blocks:
        # Exclude TLC's timing footer and other diagnostics from the replay artifact.
        block = block.partition("\n\n")[0].partition("Finished checking temporal properties")[0]
        values = {}
        for name, literal in re.findall(r"(?m)^/\\ (\w+) = (.*)$", block):
            if literal in ("TRUE", "FALSE"):
                values[name] = literal == "TRUE"
            elif re.fullmatch(r"-?\d+", literal):
                values[name] = int(literal)
            elif re.fullmatch(r"\{(?:\d+(?:, \d+)*)?\}", literal):
                values[name] = [int(n) for n in re.findall(r"\d+", literal)]
            elif re.fullmatch(r'"[^"\\]*"', literal):
                values[name] = json.loads(literal)
        event = re.search(r'/\\ event = \[op \|-> "(\w+)", tx \|-> (\d+)\]', block)
        states.append({"values": values, "event": {"op": event[1], "tx": int(event[2])} if event else None,
                       "raw": block.strip()})
    if len(states) < 2:
        raise RuntimeError("expected a nontrivial counterexample/witness")
    trace: dict[str, Any] = {"states": states}
    if back := re.search(r"(?m)^Back to state (\d+):", stdout):
        target = int(back[1]) - 1
        if not 0 <= target < len(states):
            raise RuntimeError("TLC cycle points outside the trace")
        trace["loop_start"] = target
    path.write_text(json.dumps(trace, indent=2) + "\n")


def check(case: dict[str, Any], jar: Path, java: str, timeout: int, output: Path) -> dict[str, Any]:
    dest = output / case["name"]
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "result.json").unlink(missing_ok=True)
    model = case["module"]
    shutil.copyfile(ROOT / "models" / (model + ".tla"), dest / (model + ".tla"))
    invariants = list(case["invariants"])
    properties = case.get("properties", [])
    temporal = case["expected"] in properties
    if case["expected"] and not temporal and case["expected"] not in invariants:
        invariants.append(case["expected"])
    config = "SPECIFICATION Spec\nCHECK_DEADLOCK FALSE\nCONSTANTS\n"
    config += "".join(f"  {k} = {v}\n" for k, v in case["constants"].items())
    config += "INVARIANTS\n" + "".join(f"  {x}\n" for x in invariants)
    if properties:
        config += "PROPERTIES\n" + "".join(f"  {x}\n" for x in properties)
    (dest / (model + ".cfg")).write_text(config)
    trace = dest / "trace.json"
    trace.unlink(missing_ok=True)  # never accept a trace left by an earlier run
    cmd = [java, "-Xmx1g", "-XX:+UseParallelGC", "-XX:ActiveProcessorCount=2", f"-Djava.io.tmpdir={dest}",
           "-cp", str(jar), "tlc2.TLC", "-workers", "1", "-seed", "1", "-fp", "0",
           "-cleanup", "-metadir", str(dest / "states"),
           "-config", model + ".cfg", model]
    try:
        result = subprocess.run(cmd, cwd=dest, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=timeout)
    except subprocess.TimeoutExpired as e:
        (dest / "tlc.log").write_bytes(e.stdout or b"")
        raise RuntimeError(f"{case['name']}: timeout; verification is incomplete") from e
    (dest / "tlc.log").write_text(result.stdout)
    violation = re.search(r"Invariant (\w+) is violated", result.stdout)
    lasso = "Temporal properties were violated" in result.stdout and (
        "Back to state" in result.stdout or "Stuttering" in result.stdout)
    if violation or lasso:
        export_trace(result.stdout, trace)
    expected = case["expected"]
    if temporal:
        ok = properties == [expected] and result.returncode == 13 and lasso and not violation and trace.exists()
    elif expected:
        ok = result.returncode == 12 and violation is not None and violation[1] == expected and trace.exists()
    else:
        ok = result.returncode == 0 and "Model checking completed. No error has been found." in result.stdout
        if properties:
            ok = ok and "Checking temporal properties" in result.stdout
    if not ok:
        raise RuntimeError(f"{case['name']}: unexpected TLC result (exit {result.returncode})\n{result.stdout[-4500:]}")
    counts = re.search(r"([\d,]+) states generated, ([\d,]+) distinct states found", result.stdout)
    summary = {**case, "outcome": "counterexample" if expected else "checked",
               "model_sha256": hashlib.sha256((dest / (model + ".tla")).read_bytes()).hexdigest(),
               "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest() if trace.exists() else None,
               "tlc_version": VERSION,
               "distinct_states": int(counts[2].replace(",", "")) if counts else None}
    (dest / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="download the checksum-pinned TLC jar if missing")
    parser.add_argument("--jar", type=Path, default=ROOT / ".tools" / "tla2tools.jar")
    parser.add_argument("--java", default=os.environ.get("JAVA", "java"))
    parser.add_argument("--timeout", type=int, default=180, help="seconds per model; a timeout is a failure")
    parser.add_argument("--case", action="append", dest="names", help="run only this named case; repeatable")
    parser.add_argument("--module", action="append", help="run a module and all its controls; repeatable")
    parser.add_argument("--jobs", type=int, default=4, help="parallel JVMs, each running one single-worker TLC")
    parser.add_argument("--output", type=Path, default=ROOT / ".runs")
    parser.add_argument("--replay", action="store_true", help="also run Python tests with this interpreter")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    selected = [c for c in cases() if (not args.names and not args.module) or
                c["name"] in (args.names or []) or c["module"] in (args.module or [])]
    if args.module and set(args.module) - {c["module"] for c in selected}:
        parser.error("unknown module")
    if len({c["name"] for c in selected}) != len(selected):
        parser.error("duplicate case names share an output directory")
    if not selected or (args.names and set(args.names) - {c["name"] for c in selected}):
        parser.error("unknown case name")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").unlink(missing_ok=True)
    jar = tool(args.jar, args.bootstrap)

    def run(case: dict[str, Any]) -> dict[str, Any]:
        return check(case, jar, args.java, args.timeout, output)

    # Each case has its own metadir. Emit results in declaration order even on a busy host.
    summaries = []
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        for summary in workers.map(run, selected):
            summaries.append(summary)
            print(f"{summary['name']}: {summary['outcome']} {summary['expected'] or ''} "
                  f"({summary['distinct_states']} states)", flush=True)
    (output / "report.json").write_text(json.dumps(summaries, indent=2) + "\n")
    if args.replay:
        return subprocess.call([sys.executable, "-m", "pytest", str(ROOT), "-q", "--hypothesis-seed=20261226"],
                               cwd=ROOT.parents[2], env={**os.environ, "FORMAL_RUNS": str(output)})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
