----------------------------- MODULE Manifest -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES required, optional, conflict, missing, loaded, verdict
vars == <<required, optional, conflict, missing, loaded, verdict>>
U == 1..3
Edges == {e \in U \X U : e[1] # e[2]}
\* Resolve service names to their local providers. Host services are roots.
\* A cycle is equivalent to a nonempty subset with no possible first loader.
HasCycle == \E S \in (SUBSET U) \ {{}} : \A i \in S : \E j \in S : <<i,j>> \in required
Init ==
    /\ required \in SUBSET Edges /\ optional \in SUBSET (Edges \ required)
    /\ conflict \in BOOLEAN /\ missing \in BOOLEAN
    /\ loaded = {} /\ verdict = "checking"
Next ==
    /\ verdict = "checking"
    /\ LET edges == IF Bug = "RequireOptional" THEN required \cup optional ELSE required
           ready == {i \in U \ loaded : \A j \in U : <<i,j>> \in edges => j \in loaded}
       IN IF missing \/ (conflict /\ Bug # "AllowConflict")
          THEN /\ verdict' = "reject" /\ UNCHANGED loaded
          ELSE IF ready # {}
               THEN /\ loaded' = loaded \cup ready /\ UNCHANGED verdict
               ELSE /\ verdict' = IF loaded = U \/ Bug = "AllowCycle" THEN "accept" ELSE "reject"
                    /\ UNCHANGED loaded
    /\ UNCHANGED <<required, optional, conflict, missing>>
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Terminates == <>(verdict # "checking")
Exclusive == verdict = "accept" => ~conflict
Resolvable == verdict = "accept" => ~missing /\ ~HasCycle
Complete == verdict = "reject" => missing \/ conflict \/ HasCycle
NeverOptionalCycle == ~(verdict = "accept" /\ {<<1,2>>, <<2,1>>} \subseteq optional)
NeverRejectedCycle == ~(verdict = "reject" /\ ~missing /\ ~conflict /\ required = {<<1,2>>, <<2,1>>})
=============================================================================
