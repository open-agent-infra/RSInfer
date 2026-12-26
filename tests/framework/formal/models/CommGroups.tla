----------------------------- MODULE CommGroups -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANT Bug
\* A process owns Gloo. A retained device group is a HANDLE, with
\* GRAPH/DESCRIPTOR references above it and storage below it.
VARIABLES phase, old, temp, warm, winner, pending, violation, op
v == <<phase,old,temp,warm,winner,pending,violation,op>>
Init == /\ phase = "live" /\ old = 0..3 /\ temp = FALSE /\ warm = FALSE
        /\ winner = "none" /\ pending = TRUE /\ violation = FALSE /\ op = "init"
Choose == /\ phase = "live" /\ op' \in {"shrink","reload","reinit"}
          /\ phase' = IF op' = "reinit" THEN "warm" ELSE "decide"
          /\ temp' = (op' = "reinit")
          /\ UNCHANGED <<old,warm,winner,pending,violation>>
Warm == /\ phase = "warm" /\ op' \in {"pass","fail"} /\ warm' = (op' = "pass")
        /\ phase' = IF warm' THEN "decide" ELSE "rollback"
        /\ temp' = (warm' \/ Bug = "LeakWarmup")
        /\ UNCHANGED <<old,winner,pending,violation>>
Decide == /\ phase = "decide" /\ phase' \in {"commit","rollback"}
          /\ op' = phase' /\ UNCHANGED <<old,temp,warm,winner,pending,violation>>
Adopt == /\ phase \in {"commit","rollback"} /\ phase' = "retire"
         /\ winner' = IF phase = "rollback" THEN "old" ELSE "next"
         /\ temp' = (temp /\ (winner' = "next" \/ (~warm /\ Bug = "LeakWarmup")))
         /\ op' = "adopt" /\ UNCHANGED <<old,warm,pending,violation>>
Drop(i) ==
    /\ phase = "retire" /\ i \in old /\ (winner = "next" \/ Bug = "DestroyRestored")
    /\ (Bug = "HandleFirst" \/ \A j \in old : j <= i)
    /\ old' = old \ {i} /\ op' = "drop"
    /\ violation' = (violation \/ \E j \in old : j > i)
    /\ UNCHANGED <<phase,temp,warm,winner,pending>>
Finish == /\ phase = "retire" /\ (old = {} \/ winner = "old" \/ Bug = "PublishEarlyGroup")
          /\ pending' = FALSE /\ phase' = "end" /\ op' = "finish"
          /\ UNCHANGED <<old,temp,warm,winner,violation>>
Next == Choose \/ Warm \/ Decide \/ Adopt \/ (\E i \in 0..3 : Drop(i)) \/ Finish
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Ordered == ~violation
Retained == winner = "old" => old = 0..3
Unpublished == phase = "rollback" /\ ~warm => ~temp
Released == ~pending /\ winner = "next" => old = {}
Settled == <>~pending
NeverWarmFail == op # "fail"
NeverRestoredGroup == ~(winner = "old" /\ warm /\ ~pending)
NeverNewGroup == ~(winner = "next" /\ temp /\ ~pending)
=============================================================================
