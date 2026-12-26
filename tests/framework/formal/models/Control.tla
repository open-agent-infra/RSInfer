----------------------------- MODULE Control -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES phase, service, config, seen, remote, durable, local, stale, op
vars == <<phase, service, config, seen, remote, durable, local, stale, op>>
Services == {"ctrl.api@1", "ctrl.identity@1", "ctrl.deps@1", "ctrl.manifest@1"}
Init ==
    /\ phase = "idle" /\ service = Services /\ config = 1 /\ seen = 1
    /\ remote = "old" /\ durable = "none" /\ local = FALSE /\ stale = FALSE /\ op = "Init"
Prepare ==
    /\ phase = "idle" /\ phase' = "prepared" /\ op' = "Prepare"
    /\ local' = TRUE /\ remote' = "prepared"
    /\ UNCHANGED <<service, config, seen, durable, stale>>
LateAbort ==
    /\ local /\ ~stale /\ stale' = TRUE /\ op' = "LateAbort"
    /\ local' = (Bug # "ForgetLocal")
    /\ UNCHANGED <<phase, service, config, seen, remote, durable>>
Execute ==
    /\ phase = "prepared" /\ op' = "Execute"
    /\ service' \in SUBSET Services /\ config' = 2 /\ seen' = 2 /\ remote' = "paused"
    /\ phase' = IF service' = Services \/ Bug = "SkipServices" THEN "executed" ELSE "bad"
    /\ UNCHANGED <<durable, local, stale>>
Decide ==
    /\ phase \in {"prepared","executed","bad"}
    /\ durable' \in (IF phase = "executed" THEN {"commit","abort"} ELSE {"abort"})
    /\ phase' = IF durable' = "commit" THEN "committing" ELSE "undo"
    /\ op' = "Decide"
    /\ UNCHANGED <<service, config, seen, remote, local, stale>>
Undo ==
    /\ phase = "undo" /\ op' = "Restore" /\ config' = 1
    /\ seen' = IF Bug = "ReverseFirst" THEN config ELSE 1
    /\ service' \in {Services,{}} /\ local' = FALSE
    /\ phase' = IF service' = Services THEN "localDone" ELSE "fenced"
    /\ remote' = IF Bug = "RemoteFirst" THEN "open" ELSE remote
    /\ UNCHANGED <<durable, stale>>
Commit ==
    /\ phase = "committing" /\ phase' = "localDone" /\ op' = "Commit" /\ local' = FALSE
    /\ UNCHANGED <<service, config, seen, remote, durable, stale>>
Confirm ==
    /\ phase = "localDone" /\ phase' = "done" /\ op' = "Confirm" /\ remote' = "open"
    /\ UNCHANGED <<service, config, seen, durable, local, stale>>
Next == Prepare \/ LateAbort \/ Execute \/ Decide \/ Undo \/ Commit \/ Confirm
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
ServicesReady == phase \in {"executed","committing","localDone","done"} => service = Services
Preserved == phase \in {"prepared","executed","bad","undo","committing"} => local
Restored == phase \in {"localDone","done"} => config = seen /\ config = (IF durable = "commit" THEN 2 ELSE 1)
LocalFirst == remote = "open" => phase = "done"
Outcome == <>(phase \in {"done","fenced"})
NeverControlCommit == ~(phase = "done" /\ durable = "commit")
NeverControlRollback == ~(phase = "done" /\ durable = "abort" /\ stale)
NeverControlFence == phase # "fenced"
=============================================================================
