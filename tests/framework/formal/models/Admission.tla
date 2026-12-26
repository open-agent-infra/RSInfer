----------------------------- MODULE Admission -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES normal, internal, fault, streak, op, valid
vars == <<normal, internal, fault, streak, op, valid>>
\* Track a waiting head, one internal and a fault. Both priority lanes
\* can refill without bound. Stale means computed under a previous identity.
Init ==
    /\ normal = TRUE /\ internal = "fresh" /\ fault = "none"
    /\ streak = 0 /\ op = "Init" /\ valid = TRUE
Push ==
    \/ /\ internal = "none" /\ internal' \in {"fresh", "stale"}
       /\ op' = "Internal" /\ UNCHANGED <<normal, fault, streak, valid>>
    \/ /\ fault = "none" /\ fault' \in {"fresh", "stale"}
       /\ op' = "Fault" /\ UNCHANGED <<normal, internal, streak, valid>>
Urgent ==
    /\ fault # "none" /\ Bug # "SkipFault"
    /\ op' = IF fault = "stale" THEN "DropFault" ELSE "RunFault"
    /\ streak' = IF Bug = "ResetCredit" /\ fault = "fresh" THEN 0 ELSE streak
    /\ fault' = "none" /\ UNCHANGED <<normal, internal, valid>>
Regular ==
    /\ (fault = "none" \/ Bug = "SkipFault")
    /\ UNCHANGED fault
    /\ IF internal # "none" /\ (streak = 0 \/ ~normal)
       THEN LET stale == internal = "stale" /\ Bug # "RunStale" IN
            /\ op' = IF stale THEN "Drop" ELSE "RunInternal"
            /\ streak' = IF stale \/ ~normal THEN streak ELSE 1
            /\ valid' = (stale \/ internal = "fresh")
            /\ internal' = "none" /\ UNCHANGED normal
       ELSE /\ normal /\ normal' = FALSE /\ op' = "Apply" /\ streak' = 0
            /\ UNCHANGED <<internal, valid>>
Next == Push \/ Urgent \/ Regular
\* The worker completes work; nonfault dispatch opportunities recur.
Spec == Init /\ [][Next]_vars /\ WF_vars(Urgent) /\ SF_vars(Regular)
Priority == op \in {"RunInternal", "Drop", "Apply"} => fault = "none"
Fresh == valid
NoStarvation == <>~normal
NeverInterrupt == ~(normal /\ op = "RunFault" /\ streak = 1)
NeverStale == op # "DropFault"
=============================================================================
