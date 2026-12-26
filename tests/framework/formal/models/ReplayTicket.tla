----------------------------- MODULE ReplayTicket -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* Verify and prefill publish single-use metadata. A failed preparation
\* consumes the prior ticket too. Step identity includes the batch object.
VARIABLES op, ticket, previous, reused, same, turn, valid, graph
v == <<op,ticket,previous,reused,same,turn,valid,graph>>
Init == /\ op = "init" /\ ticket = "none" /\ previous = "none" /\ reused = FALSE
        /\ same = TRUE /\ turn = 0 /\ valid = TRUE /\ graph = FALSE
Begin(k) ==
    /\ k \in {"verify","prefill","idle","draft","lookup","fail","failedVerify"} /\ op' = k
    /\ graph' = (k = "verify" /\ (valid \/ Bug = "StaleReplay"))
    /\ ticket' = CASE graph' -> "verify"
                  [] k = "prefill" -> "prefill"
                  [] k = "fail" /\ Bug = "PublishFailed" -> "prefill"
                  [] k = "failedVerify" /\ Bug = "PublishUnfinished" -> "verify"
                  [] ticket = "verify" /\ Bug = "LeakVerify" -> ticket
                  [] OTHER -> "none"
    /\ previous' = IF valid /\ k = "verify" THEN "verify" ELSE IF k = "prefill" THEN k ELSE "none"
    /\ reused' = FALSE /\ same' = TRUE /\ UNCHANGED valid
Consume(k) ==
    /\ k \in {"verify","prefill"} /\ op' = IF k = "verify" THEN "extend" ELSE "reuse"
    /\ (k = "verify" => ticket # "prefill")
    /\ same' \in BOOLEAN
    /\ reused' = (ticket = k /\ (same' \/ k = "verify" \/ Bug = "EqualNotSame"))
    /\ ticket' = IF Bug = "KeepTicket" THEN ticket ELSE "none"
    /\ previous' = "none" /\ graph' = FALSE /\ UNCHANGED valid
Revoke == /\ valid /\ valid' = FALSE /\ graph' = FALSE /\ op' = "close"
          /\ ticket' = "none" /\ previous' = "none" /\ reused' = FALSE /\ same' = FALSE
Next == \/ /\ turn < 4 /\ turn' = turn+1
           /\ Revoke \/ (\E k \in {"verify","prefill","idle","draft","lookup","fail","failedVerify"} : Begin(k) \/ Consume(k))
        \/ /\ turn = 4 /\ ticket # "none" /\ Begin("lookup") /\ UNCHANGED turn
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Admitted == graph => valid
Exact == ticket = previous
Identity == op = "reuse" /\ reused => same
Finish == <>(turn = 4 /\ ticket = "none")
NeverFailedVerify == ~(op = "failedVerify" /\ turn = 2 /\ valid)
NeverVerifyIdle == ~(op = "idle" /\ turn = 2 /\ valid)
NeverReusePrefill == ~(op = "reuse" /\ reused)
NeverExtendVerify == ~(op = "extend" /\ reused)
NeverLateExtend == ~(op = "extend" /\ ~reused /\ turn = 3)
=============================================================================
