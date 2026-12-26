----------------------------- MODULE BatchDelta -----------------------------
EXTENDS Naturals, Sequences
CONSTANT Bug
\* CPU row owner, device page labels, previous token and the scheduler's
\* view are intentionally distinct. Full repair after any interrupted step.
VARIABLES step, phase, full, invalid, cpu, gpu, token, want, pad, fault, op
v == <<step,phase,full,invalid,cpu,gpu,token,want,pad,fault,op>>
Init == /\ step = 1 /\ phase = "check" /\ full = TRUE /\ invalid = TRUE
        /\ cpu = 0 /\ gpu = 0 /\ token = 0 /\ want = 0 /\ pad = 0 /\ fault = "none" /\ op = "init"
Check == /\ phase = "check" /\ step <= 3
         /\ phase' = IF invalid /\ ~full /\ Bug # "UsePartial" THEN "retry" ELSE "apply"
         /\ op' = "check" /\ UNCHANGED <<step,full,invalid,cpu,gpu,token,want,pad,fault>>
Retry == /\ phase = "retry" /\ Bug # "DropResync"
         /\ phase' = "check" /\ full' = TRUE /\ op' = "resync"
         /\ UNCHANGED <<step,invalid,cpu,gpu,token,want,pad,fault>>
Apply == /\ phase = "apply" /\ phase' = "assign" /\ cpu' = step
         /\ token' = IF Bug = "KeepLast" THEN token ELSE 0
         /\ invalid' = FALSE /\ op' = "apply"
         /\ UNCHANGED <<step,full,gpu,want,pad,fault>>
Assign == /\ phase = "assign" /\ phase' = "forward" /\ gpu' = cpu
          /\ pad' = IF Bug = "RowZero" THEN cpu ELSE pad
          /\ op' = "assign" /\ UNCHANGED <<step,full,invalid,cpu,token,want,fault>>
Fail == /\ phase \in {"assign","forward"} /\ fault = "none" /\ step < 3
        /\ invalid' = ~(phase = "assign" /\ Bug = "UncaughtApply")
        /\ fault' = phase /\ phase' = "check" /\ full' = FALSE /\ step' = step+1 /\ op' = "failure"
        /\ UNCHANGED <<cpu,gpu,token,want,pad>>
Commit == /\ phase = "forward" /\ token' = cpu /\ want' = cpu /\ phase' = "check"
          /\ full' = FALSE /\ step' = step+1 /\ op' = "commit"
          /\ UNCHANGED <<invalid,cpu,gpu,pad,fault>>
Next == Check \/ Retry \/ Apply \/ Assign \/ Fail \/ Commit
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Coherent == phase = "check" /\ ~invalid => cpu = want /\ gpu = want /\ token = want
Repaired == phase = "apply" => full \/ ~invalid
Private == pad = 0
NoOldToken == phase \in {"assign","forward"} => token = 0
Done == <>(step = 4 /\ want = 3)
NeverHalfAssignment == ~(fault = "assign" /\ cpu # gpu /\ phase = "retry")
NeverFailedForward == ~(fault = "forward" /\ op = "resync")
NeverRepairSuccess == ~(fault # "none" /\ want = 3)
=============================================================================
