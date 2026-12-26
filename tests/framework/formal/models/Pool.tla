------------------------------ MODULE Pool -------------------------------
EXTENDS Naturals
CONSTANT Bug
\* One private item shared by two successive admissions. Reservation epochs
\* may have a gap. The second admission can fail on a different state kind.
VARIABLES free, one, two, pending, high, requested, tried, rollback, op, available, owned, second
vars == <<free,one,two,pending,high,requested,tried,rollback,op,available,owned,second>>
Items == {0}
Init ==
    /\ free = {} /\ one = Items /\ two = {} /\ pending = {3,5}
    /\ high = 0 /\ requested = FALSE /\ tried = FALSE /\ rollback = FALSE /\ op = "Reserve"
    /\ available = FALSE /\ owned = TRUE /\ second = FALSE

Collect ==
    LET ready == requested' /\ high' >= 5 /\ (pending' = {} \/ Bug = "HighWater")
                 /\ ~(Bug = "ForgetRetry" /\ requested)
    IN /\ one' = IF ready THEN {} ELSE one
       /\ free' = IF ready THEN free \cup one ELSE free
       /\ UNCHANGED <<two,tried,rollback>>
Release ==
    /\ ~requested /\ requested' = TRUE /\ op' = "Release"
    /\ UNCHANGED <<pending,high>> /\ Collect
Retire(e) ==
    /\ e \in pending /\ pending' = pending \ {e}
    /\ high' = IF high > e THEN high ELSE e
    /\ op' = IF e = 3 THEN "Earlier" ELSE "Later"
    /\ UNCHANGED requested /\ Collect
Admit ==
    /\ ~tried /\ (free # {} \/ Bug = "DuplicateGrant")
    /\ tried' = TRUE /\ two' = Items /\ free' = {} /\ op' = "Admit"
    /\ UNCHANGED <<pending,one,high,requested,rollback>>
Cancel ==
    /\ two # {} /\ op' = "Cancel" /\ rollback' = TRUE
    /\ free' = IF Bug = "ForgetCancel" THEN free ELSE free \cup two
    /\ two' = {}
    /\ UNCHANGED <<pending,one,high,requested,tried>>
Next == /\ Release \/ (\E e \in {3,5}: Retire(e)) \/ Admit \/ Cancel
        /\ available' = (free' # {}) /\ owned' = (one' # {}) /\ second' = (two' # {})
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Exclusive == one \cap two = {} /\ one \cap free = {} /\ two \cap free = {}
Conserved == one \cup two \cup free = Items
NoEarlyReturn == pending # {} \/ ~requested => one = Items
Returned == <>(pending = {} /\ requested /\ free = Items /\ tried)
NeverReversed == ~(pending = {3} /\ requested)
NeverRecycled == two = {}
NeverPoolRollback == ~rollback
=============================================================================
