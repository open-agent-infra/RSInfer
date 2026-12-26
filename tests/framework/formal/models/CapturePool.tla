----------------------------- MODULE CapturePool -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* One handle under construction, optionally sharing a pool with a sibling.
VARIABLES phase, ready, raw, desc, backing, count, other, failed, retried, op
v == <<phase,ready,raw,desc,backing,count,other,failed,retried,op>>
Init == /\ phase = "warm" /\ ready = FALSE /\ raw = TRUE /\ desc = TRUE /\ backing = TRUE
        /\ other \in 0..1 /\ count = 1+other /\ failed = FALSE /\ retried = FALSE /\ op = "create"
Progress ==
    /\ phase \in {"warm","capture","audit","join"}
    /\ phase' = CASE phase = "warm" -> "capture" [] phase = "capture" -> "audit"
                  [] phase = "audit" -> "join" [] OTHER -> "serve"
    /\ ready' = (phase' = "serve" \/ (phase' = "join" /\ Bug = "BeforeJoin"))
    /\ op' = phase' /\ UNCHANGED <<raw,desc,backing,count,other,failed,retried>>
Fail ==
    /\ phase \in {"warm","capture","audit","join"}
    /\ phase' = IF Bug = "OutsideGuard" /\ phase \in {"warm","join"} THEN "leaked" ELSE "reset"
    /\ failed' = TRUE /\ ready' = FALSE /\ op' = "failure"
    /\ UNCHANGED <<raw,desc,backing,count,other,retried>>
Close ==
    /\ phase = "serve" /\ phase' = "reset" /\ ready' = FALSE /\ op' = "close"
    /\ UNCHANGED <<raw,desc,backing,count,other,failed,retried>>
Retry ==
    /\ phase = "reset" /\ ~retried /\ retried' = TRUE /\ op' = "retry"
    /\ phase' = IF Bug = "LoseReset" THEN "leaked" ELSE phase
    /\ UNCHANGED <<ready,raw,desc,backing,count,other,failed>>
Reset ==
    /\ phase = "reset" /\ phase' = "descriptor" /\ raw' = FALSE /\ op' = "reset"
    /\ backing' = (Bug # "FreeBackingFirst")
    /\ count' = IF Bug = "PoolEarly" THEN other ELSE count
    /\ UNCHANGED <<ready,desc,other,failed,retried>>
Unpin ==
    /\ phase = "descriptor" /\ phase' = "storage" /\ desc' = FALSE /\ op' = "descriptor"
    /\ UNCHANGED <<ready,raw,backing,count,other,failed,retried>>
Finish ==
    /\ phase = "storage" /\ phase' = "end" /\ backing' = FALSE /\ count' = other /\ op' = "release"
    /\ UNCHANGED <<ready,raw,desc,other,failed,retried>>
Next == Progress \/ Fail \/ Close \/ Retry \/ Reset \/ Unpin \/ Finish
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Ready == ready <=> phase = "serve"
Ordered == (raw => desc) /\ (desc => backing)
Pool == count = other+(IF backing THEN 1 ELSE 0)
Retires == <>(phase = "end")
NeverCaptureRetry == ~(phase = "end" /\ retried /\ ~failed)
NeverCaptureFailure == ~(phase = "end" /\ failed)
NeverSharedPool == ~(phase = "end" /\ other = 1 /\ ~failed)
=============================================================================
