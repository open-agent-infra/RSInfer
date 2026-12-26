--------------------------- MODULE CapacityGate ---------------------------
EXTENDS Naturals
CONSTANT Bug
\* Ordinary work has drained. The cache may still own a transfer.
\* Rank 0 used to limit the domain to one page. Both new stores are larger.
Modes == {"refuse","wait","force"}
Ranks == {0,1}
VARIABLES mode, gate, cache, phase, held, current, invalid, wanted, old,
          queued, rejected, installed, reports, small, op
vars == <<mode,gate,cache,phase,held,current,invalid,wanted,old,
          queued,rejected,installed,reports,small,op>>
Init ==
    /\ mode \in Modes /\ gate \in BOOLEAN /\ cache \in BOOLEAN
    /\ phase = "Begin" /\ held = FALSE /\ current = {} /\ invalid = FALSE
    /\ wanted = {} /\ old = FALSE /\ queued = FALSE /\ rejected = FALSE
    /\ installed = FALSE /\ reports = Ranks /\ small = TRUE /\ op = "Init"
Drain ==
    /\ phase = "Begin" /\ op' = "Drain"
    /\ phase' = IF cache /\ Bug # "IgnoreCache" THEN "Waiting" ELSE "Paused"
    /\ held' = (phase' = "Paused" /\ gate)
    /\ UNCHANGED <<mode,gate,cache,current,invalid,wanted,old,queued,rejected,installed,reports,small>>
Complete ==
    /\ phase = "Waiting" /\ cache /\ cache' = FALSE /\ op' = "Cache"
    /\ UNCHANGED <<mode,gate,phase,held,current,invalid,wanted,old,queued,rejected,installed,reports,small>>
Ack ==
    /\ phase = "Waiting" /\ ~cache /\ phase' = "Paused" /\ held' = gate /\ op' = "Ack"
    /\ UNCHANGED <<mode,gate,cache,current,invalid,wanted,old,queued,rejected,installed,reports,small>>
Decide ==
    /\ phase \in {"Paused","Waiting"}
    /\ op' \in (IF phase = "Paused" THEN {"Commit","Abort"} ELSE {"Abort"})
    /\ phase' = IF op' = "Commit" THEN "Refresh" ELSE "Aborted"
    /\ wanted' = IF op' = "Commit" THEN Ranks ELSE {}
    /\ held' = (held /\ op' = "Abort" /\ Bug = "AbortHeld")
    /\ reports' = IF op' = "Commit" /\ Bug # "KeepReports" THEN {} ELSE reports
    /\ small' = (0 \in reports')
    /\ UNCHANGED <<mode,gate,cache,current,invalid,old,queued,rejected,installed>>
Late ==
    /\ phase = "Refresh" /\ ~old /\ old' = TRUE /\ op' = "Old"
    /\ reports' = IF Bug = "InstallOld" THEN reports \cup {0} ELSE reports
    /\ small' = (Bug = "InstallOld")
    /\ UNCHANGED <<mode,gate,cache,held,phase,current,invalid,queued,rejected,installed,wanted>>
Malformed ==
    /\ phase = "Refresh" /\ current = {0} /\ ~invalid
    /\ invalid' = TRUE /\ op' = "Malformed" /\ reports' = Ranks
    /\ wanted' = IF Bug = "BadCapacity" THEN {} ELSE wanted
    /\ UNCHANGED <<mode,gate,cache,held,phase,current,old,queued,rejected,installed,small>>
Fresh(r) ==
    /\ phase = "Refresh" /\ r \notin current
    /\ op' = IF r = 0 THEN "A" ELSE "B"
    /\ current' = current \cup {r} /\ installed' = (current' = Ranks)
    /\ reports' = reports \cup {r} /\ small' = (small /\ r # 0)
    /\ wanted' = IF Bug = "StuckCapacity" THEN wanted ELSE wanted \ {r}
    /\ UNCHANGED <<mode,gate,cache,held,phase,invalid,old,queued,rejected>>
Request ==
    /\ phase = "Refresh" /\ ~queued /\ queued' = TRUE /\ op' = "Enqueue"
    /\ rejected' = (Bug = "RejectGrowth" /\ ~installed)
    /\ UNCHANGED <<mode,gate,cache,held,phase,current,invalid,wanted,old,installed,reports,small>>
Plan ==
    /\ phase = "Refresh" /\ queued /\ (wanted = {} \/ Bug = "SkipCapacity")
    /\ phase' = "Serving" /\ op' = "Plan"
    /\ UNCHANGED <<mode,gate,cache,held,current,invalid,wanted,old,queued,rejected,installed,reports,small>>
Next == Drain \/ Complete \/ Ack \/ Decide \/ Late \/ Malformed \/ (\E r \in Ranks: Fresh(r)) \/ Request \/ Plan
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
TransferFence == phase \in {"Paused","Refresh","Serving"} => ~cache
Reopened == held <=> (phase = "Paused" /\ gate)
FreshReports == phase = "Refresh" => ~small /\ reports = (IF invalid THEN Ranks ELSE current)
Capacity == phase = "Refresh" => Ranks \ wanted \subseteq current
CanServe == phase = "Serving" => installed
NoStaleReject == ~rejected
Resumed == <>(phase \in {"Aborted","Serving"})
NeverCacheDrain == ~(op = "Ack" /\ held /\ mode = "force")
NeverInvalidCapacity == ~(invalid /\ phase = "Serving")
NeverOldCapacity == ~(old /\ queued /\ ~installed /\ wanted = {0})
NeverLateShrink == ~(op = "Old" /\ installed)
NeverCacheAbort == ~(op = "Abort" /\ mode = "refuse" /\ cache)
=============================================================================
