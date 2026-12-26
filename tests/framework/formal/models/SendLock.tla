----------------------------- MODULE SendLock -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* The I/O writer publishes the successful generation under the same
\* per-send lock that serializes cancellation. Retry preserves ownership.
VARIABLES io, cancel, lock, wrote, receipt, abort, client
v == <<io,cancel,lock,wrote,receipt,abort,client>>
Init == /\ io = 0 /\ cancel = FALSE /\ lock = FALSE /\ wrote = FALSE /\ receipt = FALSE /\ abort = FALSE /\ client = "wait"
Begin == /\ io = 0 /\ ~cancel /\ io' = 1 /\ lock' = (Bug # "UnlockedSend")
         /\ UNCHANGED <<wrote,receipt,cancel,abort,client>>
Write == /\ io = 1 /\ io' = 2 /\ wrote' = TRUE
         /\ lock' = (lock /\ Bug # "PublishOutside")
         /\ UNCHANGED <<receipt,cancel,abort,client>>
Publish == /\ io = 2 /\ io' = 3 /\ receipt' = TRUE /\ lock' = FALSE
           /\ UNCHANGED <<wrote,cancel,abort,client>>
Retry == /\ io = 1 /\ io' = 0 /\ lock' = FALSE
         /\ UNCHANGED <<wrote,receipt,cancel,abort,client>>
Expire == /\ io = 0 /\ io' = 3
          /\ UNCHANGED <<wrote,receipt,lock,cancel,abort,client>>
Cancel == /\ client = "wait" /\ ~lock /\ cancel' = TRUE
          /\ abort' = (receipt /\ Bug # "NoAbort")
          /\ client' = IF receipt /\ Bug # "LoseGeneration" THEN "after" ELSE "before"
          /\ UNCHANGED <<io,lock,wrote,receipt>>
Accept == /\ io = 3 /\ client = "wait" /\ client' = IF receipt THEN "ok" ELSE "expired"
          /\ UNCHANGED <<io,lock,wrote,receipt,cancel,abort>>
Next == Begin \/ Write \/ Publish \/ Retry \/ Expire \/ Cancel \/ Accept
Spec == Init /\ [][Next]_v /\ WF_v(Next) /\ SF_v(Expire)
Ownership == cancel => ((client = "after") <=> wrote)
Dropped == cancel /\ wrote => abort
Once == receipt => wrote /\ io = 3
Answered == <>(client # "wait")
NeverCancelledBefore == client # "before"
NeverCancelledAfter == client # "after"
NeverExpiredSend == client # "expired"
=============================================================================
