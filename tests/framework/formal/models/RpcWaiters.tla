----------------------------- MODULE RpcWaiters -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* Short and long calls on one DEALER. REQ ids are never reused.
VARIABLES pending, waiting, replies, done, open, dropped, tries, op, who
v == <<pending,waiting,replies,done,open,dropped,tries,op,who>>
Init == /\ pending = {1,2} /\ waiting = pending /\ replies = {} /\ done = FALSE
        /\ open = TRUE /\ dropped = FALSE /\ tries = 0 /\ op = "call" /\ who = 0
Timeout(i) ==
    /\ i \in waiting /\ i \notin replies
    /\ pending' = IF Bug = "LeakPending" THEN pending ELSE pending \ {i}
    /\ waiting' = waiting \ {i} /\ who' = i /\ op' \in {"timeout","cancel"}
    /\ dropped' = (op' = "timeout" /\ (waiting' = {} \/ Bug = "DropOnAny"))
    /\ open' = (open /\ ~dropped')
    /\ UNCHANGED <<replies,done,tries>>
Resolve ==
    /\ tries < 2 /\ tries' = tries+1 /\ done' = TRUE /\ who' = 2
    /\ op' = IF ~done \/ Bug = "DoubleDeferred" THEN "send" ELSE "ignored"
    /\ UNCHANGED <<pending,waiting,replies,open,dropped>>
Receive(i) ==
    /\ i \notin replies /\ (i = 1 \/ done) /\ open
    /\ op' = "receive" /\ who' = i /\ replies' = replies \cup {i}
    /\ pending' = IF Bug = "DropPeerPending" THEN {} ELSE pending \ {i}
    /\ UNCHANGED <<waiting,done,open,dropped,tries>>
Resume(i) ==
    /\ i \in waiting \cap replies /\ Bug # "NoWake"
    /\ waiting' = waiting \ {i} /\ op' = "resume" /\ who' = i
    /\ UNCHANGED <<pending,replies,done,open,dropped,tries>>
Next == Resolve \/ \E i \in {1,2} : Timeout(i) \/ Receive(i) \/ Resume(i)
Spec == Init /\ [][Next]_v /\ WF_v(Next)
DropSafe == waiting # {} => open
Accounting == pending = waiting \ replies
AtMostOnce == op = "send" => tries = 1
Returns == <>(waiting = {})
NeverShortTimeout == ~(op = "timeout" /\ who = 1 /\ waiting = {2} /\ open)
NeverLateReply == ~(op = "receive" /\ who \notin waiting)
NeverDeferredTwice == op # "ignored"
NeverPeerDropped == ~dropped
=============================================================================
