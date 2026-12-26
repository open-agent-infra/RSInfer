----------------------------- MODULE Config -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES values, staged, desired, observed, phase, op, valid
vars == <<values, staged, desired, observed, phase, op, valid>>
\* A hook reads both keys, even when only one key changed.
Keys == {"x","y"}
Init ==
    /\ desired \in SUBSET Keys /\ valid \in BOOLEAN /\ values = {} /\ staged = {}
    /\ observed = {} /\ phase = "idle" /\ op = "Init"
Stage ==
    /\ phase = "idle" /\ op' = "Stage"
    /\ phase' = IF valid THEN "staged" ELSE "rejected"
    /\ staged' = IF valid \/ Bug = "StagePartial" THEN desired ELSE {}
    /\ values' = IF Bug = "PublishStage" /\ valid THEN desired ELSE values
    /\ UNCHANGED <<desired, observed, valid>>
Discard ==
    /\ phase = "staged" /\ phase' = "aborted" /\ op' = "Discard" /\ staged' = {}
    /\ UNCHANGED <<values, desired, observed, valid>>
Commit ==
    /\ phase = "staged" /\ phase' = "executed" /\ op' = "Commit"
    /\ values' = staged /\ staged' = {}
    /\ observed' = IF Bug = "TornHook" THEN staged \ {"y"} ELSE values'
    /\ UNCHANGED <<desired, valid>>
Decide ==
    /\ phase = "executed" /\ op' \in {"Accept","Rollback"}
    /\ phase' = IF op' = "Accept" THEN "done" ELSE "aborted"
    /\ values' = IF op' = "Accept" THEN values ELSE {}
    /\ observed' = IF Bug = "SkipUndoHook" THEN observed ELSE values'
    /\ UNCHANGED <<desired, staged, valid>>
Next == Stage \/ Discard \/ Commit \/ Decide
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Invisible == phase \in {"idle","staged","rejected"} => values = {}
Atomic == phase = "rejected" => staged = {}
HookSnapshot == phase \in {"executed","done"} => values = desired /\ observed = desired
Restored == phase = "aborted" => observed = {} /\ values = {} /\ staged = {}
Terminates == <>(phase \in {"aborted","done","rejected"})
NeverBoth == ~(phase = "done" /\ desired = Keys)
NeverRollback == ~(op = "Rollback" /\ desired = Keys)
=============================================================================
