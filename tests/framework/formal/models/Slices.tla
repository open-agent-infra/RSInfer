----------------------------- MODULE Slices -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES phase, declarations, built, services, reads, imports, op, failed
vars == <<phase, declarations, built, services, reads, imports, op, failed>>
U == 1..3
Init ==
    /\ phase = "idle" /\ declarations = {} /\ built = {} /\ services = {}
    /\ reads = {} /\ imports = {} /\ op = "Init" /\ failed = FALSE
Begin ==
    /\ phase = "idle" /\ phase' = "preparing" /\ op' = "Begin"
    /\ declarations' = U /\ UNCHANGED <<built, services, reads, imports, failed>>
Slice ==
    /\ phase = "preparing" /\ built # U
    /\ LET u == CHOOSE i \in U \ built : \A j \in U \ built : i <= j IN
       /\ failed' \in BOOLEAN /\ reads' = reads \cup {u} /\ imports' = imports \cup {u}
       /\ phase' = IF failed' THEN "discard" ELSE "preparing"
       /\ op' = IF failed' THEN "Fail" ELSE "Build"
       /\ built' = IF failed' THEN built ELSE built \cup {u}
       /\ services' = IF failed' /\ Bug = "FailedService" THEN services \cup {u} ELSE built'
    /\ UNCHANGED declarations
Close ==
    /\ phase = "preparing" /\ phase' = "discard" /\ op' = "Close"
    /\ UNCHANGED <<declarations, built, services, reads, imports, failed>>
Commit ==
    /\ phase = "preparing" /\ (built = U \/ Bug = "PartialCommit")
    /\ phase' = "committed" /\ op' = "Commit"
    /\ UNCHANGED <<declarations, built, services, reads, imports, failed>>
Discard ==
    /\ phase = "discard" /\ phase' = "aborted" /\ op' = "Discard"
    /\ declarations' = {} /\ built' = {} /\ services' = {}
    /\ reads' = IF Bug = "GhostReads" THEN reads ELSE {}
    /\ imports' = IF Bug = "KeepModule" THEN imports ELSE {}
    /\ UNCHANGED failed
Next == Begin \/ Slice \/ Close \/ Commit \/ Discard
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Settled == <>(phase \in {"committed","aborted"})
Published == services = built /\ built \subseteq declarations
Complete == phase = "committed" => built = U
Clean == phase = "aborted" => declarations \cup services \cup reads \cup imports = {}
NeverSuspend == ~(op = "Close" /\ built = {1,2})
NeverSliceFail == ~(phase = "aborted" /\ failed)
NeverAll == phase # "committed"
=============================================================================
