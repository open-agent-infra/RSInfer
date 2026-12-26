----------------------------- MODULE Buckets -----------------------------
EXTENDS Integers, FiniteSets
CONSTANT Bug
\* A negative width denotes one prefill chunk. Zero is an idle domain.
\* The scheduler sends an unpadded plan to every rank. Graph choice is local.
VARIABLES a,b,draft,sent,phase,x,y,u,v,recipients,dx,dy
vars == <<a,b,draft,sent,phase,x,y,u,v,recipients,dx,dy>>
Init ==
    /\ a \in -1..2 /\ b \in -1..2 /\ (a # 0 \/ b # 0)
    /\ draft \in {0,3} /\ phase = "Choose"
    /\ sent = {} /\ x = 0 /\ y = 0 /\ u = 0 /\ v = 0 /\ recipients = 0
    /\ dx = 0 /\ dy = 0
Build ==
    /\ phase = "Choose" /\ phase' = "Wire"
    /\ x' = IF Bug = "HoldDecode" /\ draft > 0 /\ a > 0 /\ b = -1 THEN 0 ELSE a
    /\ y' = b
    /\ u' = IF Bug = "PadRows" /\ a > 0 THEN a ELSE 0
    /\ v' = 0 /\ dx' = draft /\ dy' = IF Bug = "LoseDraft" THEN 0 ELSE draft
    /\ sent' = IF Bug = "DropIdle" /\ b = 0 THEN {0,1} ELSE {0,1,2,3}
    /\ recipients' = Cardinality(sent')
    /\ UNCHANGED <<a,b,draft>>
Spec == Init /\ [][Build]_vars /\ WF_vars(Build)
Lockstep == phase = "Wire" => sent = 0..3
LocalRows == phase = "Wire" => x = a /\ y = b
NoPadding == phase = "Wire" => u = 0 /\ v = 0
DraftWidth == phase = "Wire" => dx = draft /\ dy = draft
Sent == <>(phase = "Wire")
NeverParallelDecode == ~(phase = "Wire" /\ a = 2 /\ b = -1 /\ draft = 3)
NeverIdleBucket == ~(phase = "Wire" /\ x = 2 /\ y = 0)
NeverMixedDomains == ~(phase = "Wire" /\ x = -1 /\ y = 1 /\ draft = 0)
=============================================================================
