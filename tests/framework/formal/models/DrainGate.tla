----------------------------- MODULE DrainGate -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES mode, gate, busy, step, closed, held, phase, killed, op
vars == <<mode, gate, busy, step, closed, held, phase, killed, op>>
\* gate=TRUE means a single draining process. Otherwise the frontend
\* closes first and accounts for accepted requests until they finish.
Modes == {"refuse", "wait", "force"}
Init ==
    /\ mode \in Modes /\ gate \in BOOLEAN /\ busy \in BOOLEAN /\ step \in BOOLEAN
    /\ closed = FALSE /\ held = FALSE /\ killed = FALSE /\ phase = "prepared" /\ op = "Init"
Begin ==
    /\ phase = "prepared" /\ op' = "Drain"
    /\ closed' = ~gate
    /\ phase' = IF mode = "refuse" /\ (busy \/ step) THEN "failed" ELSE "draining"
    /\ killed' = (busy /\ (mode = "force" \/ (Bug = "KillWait" /\ mode = "wait")))
    /\ busy' = (busy /\ ~killed')
    /\ UNCHANGED <<mode, gate, step, held>>
Progress ==
    /\ phase = "draining" /\ (busy \/ step)
    /\ op' = IF step THEN "Retire" ELSE "Finish"
    /\ step' = FALSE /\ busy' = (busy /\ step)
    /\ UNCHANGED <<mode, gate, closed, held, phase, killed>>
Ack ==
    /\ phase = "draining" /\ ~busy /\ (~step \/ Bug = "IgnoreFlight")
    /\ held' = (gate /\ Bug # "NoGate") /\ phase' = "drained" /\ op' = "Ack"
    /\ UNCHANGED <<mode, gate, busy, step, closed, killed>>
Admit ==
    /\ phase = "drained" /\ ~closed /\ ~held /\ ~busy
    /\ busy' = TRUE /\ op' = "Admit"
    /\ UNCHANGED <<mode, gate, step, closed, held, phase, killed>>
Timeout ==
    /\ phase = "draining" /\ (busy \/ step)
    /\ phase' = "failed" /\ op' = "Timeout"
    /\ UNCHANGED <<mode, gate, busy, step, closed, held, killed>>
Pause ==
    /\ (phase = "drained" \/ (Bug = "PrematurePause" /\ busy /\ phase \in {"prepared","draining"}))
    /\ phase' = "paused" /\ op' = "Pause"
    /\ UNCHANGED <<mode, gate, busy, step, closed, held, killed>>
Finish ==
    /\ phase \in {"drained","failed","draining","paused"}
    /\ op' \in (IF phase = "paused" THEN {"Commit","Abort"} ELSE {"Abort"})
    /\ closed' = (closed /\ Bug = "LeakGate" /\ op' = "Abort")
    /\ held' = FALSE /\ phase' = "done"
    /\ UNCHANGED <<mode, gate, busy, step, killed>>
Next == Begin \/ Progress \/ Ack \/ Timeout \/ Admit \/ Pause \/ Finish
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Reopens == <>(phase = "done" /\ ~held /\ ~closed)
Empty == phase \in {"drained","paused"} => ~busy /\ ~step
Protected == phase \in {"drained","paused"} => closed \/ held
ForceOnly == killed => mode = "force"
Open == phase = "done" => ~closed /\ ~held
NeverRefuse == ~(op = "Abort" /\ mode = "refuse" /\ busy /\ ~gate)
NeverWait == ~(op = "Timeout" /\ mode = "wait" /\ busy)
NeverForced == ~(op = "Commit" /\ killed /\ gate)
NeverHeldAbort == ~(op = "Abort" /\ gate /\ ~busy /\ ~step)
=============================================================================
