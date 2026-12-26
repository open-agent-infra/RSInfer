----------------------------- MODULE DirtyTail -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* Two independent fixed buffers. A partial copy or clear may raise.
\* Nonzero lanes are adversarial, input dimensions are in logical rows.
VARIABLES a,b,bound,width,phase,attempt,op
v == <<a,b,bound,width,phase,attempt,op>>
C == 4
Init == /\ a = {} /\ b = {} /\ bound = C /\ width = 0
        /\ phase = "idle" /\ attempt = 0 /\ op = "init"
Begin(n) ==
    /\ phase = "idle" /\ attempt < 3 /\ width' = n /\ attempt' = attempt+1
    /\ phase' = "first" /\ op' = "start" /\ UNCHANGED <<a,b,bound>>
Copy ==
    /\ phase = "first" /\ a' = a \cup (1..width) /\ phase' = "second"
    /\ op' = "input" /\ UNCHANGED <<b,bound,width,attempt>>
Second ==
    /\ phase = "second" /\ b' = b \cup (1..width) /\ phase' = "clear"
    /\ op' = "position" /\ UNCHANGED <<a,bound,width,attempt>>
Fail ==
    /\ width > 0 /\ phase \in {"second","clear"} /\ phase' = "idle" /\ op' = "failure"
    /\ bound' = IF Bug = "OldBound" THEN bound ELSE C
    /\ UNCHANGED <<a,b,width,attempt>>
Run ==
    LET tail == (width+1)..bound IN
    /\ phase = "clear" /\ phase' = "idle" /\ op' = "replay"
    /\ a' = a \ (IF Bug = "OffByOne" THEN (width+2)..bound ELSE tail)
    /\ b' = IF Bug = "SkipPositions" THEN b ELSE b \ tail
    /\ bound' = IF Bug = "NoShrink" THEN C ELSE width
    /\ UNCHANGED <<attempt,width>>
Next == (\E n \in 0..C : Begin(n)) \/ Copy \/ Second \/ Fail \/ Run
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Clean == op = "replay" => a = 1..width /\ b = 1..width
Sound == phase = "idle" => a \cup b \subseteq 1..bound
Minimal == op = "replay" => bound = width
Done == <>(attempt = 3 /\ phase = "idle")
NeverPartialCopy == ~(op = "failure" /\ a # b)
NeverClearedIdle == ~(op = "replay" /\ width = 0 /\ attempt > 1)
NeverGrown == ~(op = "input" /\ width > bound)
=============================================================================
