----------------------------- MODULE Resources -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES owner, phase, reuse, rollback, retiring, closed, failure, stale, op, kind
vars == <<owner, phase, reuse, rollback, retiring, closed, failure, stale, op, kind>>
Kinds == {"GRAPH","DESCRIPTOR","HANDLE","BACKING"}
Order == [GRAPH |-> 3, DESCRIPTOR |-> 2, HANDLE |-> 1, BACKING |-> 0]
Init ==
    /\ owner = 1 /\ phase = "active" /\ reuse \in BOOLEAN /\ rollback \in BOOLEAN
    /\ retiring = {} /\ closed = {} /\ failure \in Kinds \cup {"none"}
    /\ stale = FALSE /\ op = "Init" /\ kind = "none"
Release ==
    /\ phase = "active" /\ phase' = "pending" /\ owner' = 0 /\ op' = "Release"
    /\ UNCHANGED <<reuse, rollback, retiring, closed, failure, stale, kind>>
Transfer ==
    /\ phase = "pending" /\ phase' = "claimed" /\ op' = "Transfer"
    /\ owner' = IF reuse THEN 2 ELSE 0
    /\ UNCHANGED <<reuse, rollback, retiring, closed, failure, stale, kind>>
LateRelease ==
    /\ phase = "claimed" /\ ~stale /\ stale' = TRUE /\ op' = "LateRelease"
    /\ owner' = IF Bug = "ReleaseSuccessor" THEN 0 ELSE owner
    /\ UNCHANGED <<phase, reuse, rollback, retiring, closed, failure, kind>>
Decision ==
    /\ phase = "claimed" /\ phase' = "retiring" /\ op' = "Decision"
    /\ owner' = IF rollback THEN 3 ELSE owner
    /\ retiring' = IF owner' = 0 \/ Bug = "FreeWinner" THEN Kinds ELSE Kinds \ {"BACKING"}
    /\ UNCHANGED <<reuse, rollback, closed, failure, stale, kind>>
Retire(k) ==
    /\ phase = "retiring" /\ k \in retiring
    /\ (Bug = "WrongOrder" \/ \A j \in retiring : Order[k] >= Order[j])
    /\ kind' = k /\ op' = "Retire"
    /\ IF k = failure /\ Bug # "IgnoreClose"
       THEN /\ phase' = "fenced" /\ UNCHANGED <<retiring, closed>>
       ELSE /\ retiring' = retiring \ {k} /\ closed' = closed \cup {k}
            /\ phase' = IF retiring' = {} THEN "done" ELSE phase
    /\ UNCHANGED <<owner, reuse, rollback, failure, stale>>
Next == Release \/ Transfer \/ LateRelease \/ Decision \/ (\E k \in Kinds : Retire(k))
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
TransferSafe == phase = "claimed" => owner = (IF reuse THEN 2 ELSE 0)
Retained == owner # 0 => "BACKING" \notin (retiring \cup closed)
Ordered == \A k \in closed : \A j \in retiring : Order[k] > Order[j]
Fence == failure \notin closed /\ (phase = "fenced" => failure \in retiring)
Outcome == <>(phase \in {"done","fenced"})
NeverHandoff == ~(phase = "done" /\ stale /\ owner = 2)
NeverReverse == ~(phase = "done" /\ owner = 3)
NeverRetired == ~(closed = Kinds)
NeverPinned == ~(phase = "fenced" /\ failure = "HANDLE" /\ "BACKING" \in retiring)
=============================================================================
