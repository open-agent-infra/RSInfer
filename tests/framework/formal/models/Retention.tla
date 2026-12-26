----------------------------- MODULE Retention -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* A content hash may have any combination of roots, including shared
\* file/artifact references. Between batches the queue can acquire it.
VARIABLES roots, alive, purged, batch, op
vars == <<roots, alive, purged, batch, op>>
Owners == {"current","running","recent","queued","grace"}
Init ==
    /\ roots \in SUBSET Owners /\ alive = TRUE /\ purged = FALSE
    /\ batch = 0 /\ op = "Init"
Prune ==
    /\ batch < 2 /\ batch' = batch + 1 /\ op' = "Prune"
    /\ LET protect == CASE Bug = "LoseCandidate" -> roots \ {"running"}
                        [] Bug = "StaleBatch" /\ batch = 1 -> roots \ {"queued"}
                        [] Bug = "NoGrace" -> roots \ {"grace"}
                        [] OTHER -> roots
       IN /\ alive' = (alive /\ protect # {})
          /\ purged' = (~alive' /\ Bug # "IgnoreArtifact")
    /\ UNCHANGED roots
Between ==
    /\ batch = 1 /\ op = "Prune" /\ alive
    /\ roots' \in SUBSET Owners /\ op' = "Update"
    /\ UNCHANGED <<alive, purged, batch>>
Next == Prune \/ Between
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Retained == roots # {} => alive
Marked == ~alive => purged
Collected == batch = 2 /\ roots = {} => ~alive
Completes == <>(batch = 2)
NeverQueued == ~(batch = 2 /\ roots = {"queued"})
NeverPurged == ~purged
=============================================================================
