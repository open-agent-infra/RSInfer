------------------------------ MODULE Rebase ------------------------------
EXTENDS Naturals
CONSTANT Bug
\* The writer discovers the new reader after sending a full plan with a cache hit.
\* A restart needs space for private pages. A failed flight is abandoned on repair.
VARIABLES phase, room, cancelled, rebased, void, flight, fault, blocked, visible, full, op
vars == <<phase,room,cancelled,rebased,void,flight,fault,blocked,visible,full,op>>
Init ==
    /\ room \in BOOLEAN /\ phase = "Send" /\ flight = TRUE /\ blocked = TRUE
    /\ cancelled = FALSE /\ rebased = FALSE /\ void = FALSE /\ fault = FALSE /\ visible = FALSE /\ full = FALSE /\ op = "Sent"
Move ==
    /\ phase = "Send" /\ phase' = "Moved" /\ op' = "Move"
    /\ rebased' = room /\ cancelled' = ~room
    /\ void' = (room /\ Bug # "TrustOldPrefix")
    /\ blocked' = (Bug # "EarlyDrain") /\ full' = (Bug # "DeltaRetry")
    /\ UNCHANGED <<room,flight,fault,visible>>
Reply ==
    /\ phase = "Moved" /\ op' \in {"Resync","Sampled","Fail"}
    /\ fault' = (op' = "Fail") /\ flight' = (fault' /\ Bug # "ForgetFault")
    /\ cancelled' = (cancelled \/ fault') /\ blocked' = FALSE
    /\ visible' = (op' = "Sampled" /\ ~void /\ ~cancelled)
    /\ phase' = IF fault' THEN "Failed" ELSE IF cancelled' THEN "Done" ELSE "Retry"
    /\ UNCHANGED <<room,rebased,void,full>>
Repair ==
    /\ phase = "Failed" /\ op' = "Adopt" /\ phase' = "Done"
    /\ flight' = (Bug = "SkipAdoptFlight") /\ fault' = FALSE
    /\ UNCHANGED <<room,cancelled,rebased,void,blocked,visible,full>>
Retry ==
    /\ phase = "Retry" /\ ~flight /\ full /\ Bug # "SkipRetry"
    /\ visible' = TRUE /\ full' = FALSE /\ phase' = "Done" /\ op' = "Retry"
    /\ UNCHANGED <<room,cancelled,rebased,void,flight,fault,blocked>>
Next == Move \/ Reply \/ Repair \/ Retry
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
DrainFence == blocked = (flight /\ ~fault /\ phase # "Done")
ReplayOnly == visible => op = "Retry"
FullRetry == phase = "Retry" => full /\ rebased /\ ~cancelled
Recovery == (fault => flight /\ cancelled) /\ (phase = "Done" => ~flight)
Completes == <>(phase = "Done" /\ ~flight)
NeverFullSample == ~(op = "Retry" /\ visible)
NeverRebasedFault == ~(rebased /\ op = "Adopt")
NeverNoRoom == ~(~room /\ phase = "Done" /\ op = "Resync")
NeverDiscardedSample == ~(op = "Sampled" /\ phase = "Retry")
=============================================================================
