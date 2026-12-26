------------------------------ MODULE Recovery ------------------------------
EXTENDS Naturals
CONSTANT Bug
\* Two submitted epochs at fault time. The FIFO plan stream can still have
\* unsent records. Unknown writes are abandoned only on a repairing identity.
VARIABLES phase, v, fault, client, outbox, held, pending, full, aborted, late, op
vars == <<phase,v,fault,client,outbox,held,pending,full,aborted,late,op>>
Init ==
    /\ phase = "Running" /\ v = 1 /\ fault = FALSE /\ client = TRUE
    /\ outbox \in 0..2 /\ held = TRUE /\ pending = 2 /\ full = FALSE
    /\ aborted = FALSE /\ late = FALSE /\ op = "Init"
Fail ==
    /\ phase = "Running" /\ op' = "Fail" /\ phase' = "Stopped"
    /\ fault' = TRUE /\ client' = (Bug = "HangClient")
    /\ outbox' = IF Bug = "WriteAfterFail" THEN outbox ELSE 0
    /\ held' = (Bug # "GiveUpEarly")
    /\ UNCHANGED <<v,pending,full,aborted,late>>
Abort ==
    /\ phase = "Stopped" /\ ~aborted /\ op' = "Abort" /\ aborted' = TRUE
    /\ fault' = (Bug # "UndoFault")
    /\ UNCHANGED <<phase,v,client,outbox,held,pending,full,late>>
Change ==
    /\ phase = "Stopped" /\ phase' = "Committed" /\ op' = "Commit" /\ v' = 2
    /\ UNCHANGED <<fault,client,outbox,held,pending,full,aborted,late>>
Recover ==
    /\ phase = "Committed" /\ Bug # "StayFaulted"
    /\ phase' = "Recovering" /\ fault' = FALSE /\ op' = "Recover"
    /\ full' = (Bug # "KeepDelta")
    /\ UNCHANGED <<v,client,outbox,held,pending,aborted,late>>
Adopt ==
    /\ phase = "Recovering" /\ op' = "Adopt"
    /\ pending' = IF Bug = "SkipAdopt" THEN pending ELSE 0
    /\ phase' = "Ready" /\ held' = (pending' > 0)
    /\ UNCHANGED <<v,fault,client,outbox,full,aborted,late>>
Serve ==
    /\ phase = "Ready" /\ op' = "Serve" /\ phase' = "Serving"
    /\ UNCHANGED <<v,fault,client,outbox,full,aborted,late,held,pending>>
Late ==
    /\ phase \in {"Stopped","Ready","Serving"} /\ ~late /\ op' = "Late"
    /\ late' = TRUE /\ client' = (Bug = "StaleClient")
    /\ UNCHANGED <<v,fault,outbox,full,aborted,phase,held,pending>>
Next == Fail \/ Abort \/ Change \/ Recover \/ Adopt \/ Serve \/ Late
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Silent == phase # "Running" => ~client /\ outbox = 0
SameIdentity == phase = "Stopped" => fault /\ v = 1
KeepUntilAdopt == pending > 0 => held
Reset == phase \in {"Ready","Serving"} => v = 2 /\ ~fault /\ full /\ pending = 0 /\ ~held
Repair == <>(phase = "Serving")
NeverRepaired == ~(phase = "Serving" /\ aborted /\ late)
NeverLateAfterAdopt == ~(op = "Late" /\ phase = "Ready")
NeverAbortedFault == ~(aborted /\ phase = "Stopped")
=============================================================================
