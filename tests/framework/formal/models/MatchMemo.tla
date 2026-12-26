----------------------------- MODULE MatchMemo -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* Two DP domains. Reuse the same wire request ID with another prompt after
\* admission and reap. A split changes topology without adding a state;
\* a new checkpoint advances the insert version as well.
VARIABLES depth, version, inserted, cached, seen, memoVersion, memoInsert,
          query, extended, split, evicted, op, left, right
vars == <<depth,version,inserted,cached,seen,memoVersion,memoInsert,
          query,extended,split,evicted,op,left,right>>
D == {0,1}
Init ==
    /\ left = 0 /\ right = 0
    /\ depth = [d \in D |-> 2] /\ version = 0 /\ inserted = 0
    /\ cached = [d \in D |-> 0] /\ seen = {}
    /\ memoVersion = 0 /\ memoInsert = 0 /\ query = 1
    /\ extended = FALSE /\ split = FALSE /\ evicted = FALSE /\ op = "Init"
Fresh(d) == IF query = 1 THEN depth[d] ELSE 0
Probe ==
    /\ op # "Probe" /\ op' = "Probe"
    /\ LET valid(d) == d \in seen /\ (memoVersion = version \/
               ((memoInsert = inserted \/ Bug = "MissInsert") /\
                 (depth[d] >= cached[d] \/ Bug = "DeadMatch")))
       IN cached' = [d \in D |-> IF valid(d) THEN cached[d] ELSE Fresh(d)]
    /\ seen' = D /\ memoVersion' = version /\ memoInsert' = inserted
    /\ UNCHANGED <<depth,version,inserted,query,extended,split,evicted>>
Admit ==
    /\ op = "Probe" /\ query = 1 /\ query' = 2 /\ op' = "Reuse"
    /\ seen' = IF Bug = "LocalPop" THEN {1} ELSE {}
    /\ UNCHANGED <<depth,version,inserted,cached,memoVersion,memoInsert,extended,split,evicted>>
Mutate ==
    /\ \/ /\ ~split /\ split' = TRUE /\ op' = "Split"
          /\ UNCHANGED <<depth,inserted,extended,evicted>>
       \/ /\ ~extended /\ extended' = TRUE /\ op' = "Insert"
          /\ depth' = [depth EXCEPT ![1] = 4] /\ inserted' = 1
          /\ UNCHANGED <<split,evicted>>
       \/ /\ ~evicted /\ evicted' = TRUE /\ op' = "Evict"
          /\ depth' = [depth EXCEPT ![1] = 0]
          /\ UNCHANGED <<inserted,split,extended>>
    /\ version' = version+1
    /\ UNCHANGED <<seen,cached,memoVersion,memoInsert,query>>
Next == /\ Probe \/ Admit \/ Mutate
        /\ left' = cached'[0] /\ right' = cached'[1]
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Coherent == op = "Probe" => \A d \in D: cached[d] = Fresh(d)
Reused == <>(query = 2 /\ op = "Probe")
NeverDeepened == ~(op = "Probe" /\ cached[1] = 4 /\ split)
NeverForgot == ~(query = 2 /\ op = "Probe" /\ ~extended /\ ~evicted)
=============================================================================
