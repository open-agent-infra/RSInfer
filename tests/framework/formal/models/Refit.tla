----------------------------- MODULE Refit -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* A float and a packed integer weight at fixed addresses. Partial execute
\* is recoverable via a refill, even when the old contents are dummy.
VARIABLES source, asleep, phase, a, b, loaded, loads, fills, generation, complete, decision
v == <<source,asleep,phase,a,b,loaded,loads,fills,generation,complete,decision>>
Init == /\ source \in {0,1} /\ asleep \in BOOLEAN /\ phase = "idle"
        /\ a = source /\ b = source /\ loaded = source /\ generation = 0
        /\ loads = (IF asleep THEN 0 ELSE 1) /\ fills = loads /\ complete = FALSE /\ decision = "none"
Prepare == /\ phase = "idle" /\ phase' = IF asleep /\ Bug # "RefitAsleep" THEN "refused" ELSE "prepared"
           /\ UNCHANGED <<source,asleep,a,b,loaded,loads,fills,generation,complete,decision>>
Start == /\ phase = "prepared" /\ phase' = "writing" /\ b' = 2
         /\ generation' = IF Bug = "MoveStorage" THEN 1 ELSE generation
         /\ UNCHANGED <<source,asleep,a,loaded,loads,fills,complete,decision>>
Execute == /\ phase = "writing" /\ phase' = "done" /\ a' = 2 /\ loaded' = 2
           /\ loads' = loads+1 /\ fills' = fills+1 /\ complete' = TRUE
           /\ UNCHANGED <<source,asleep,b,generation,decision>>
Abort == /\ phase \in {"writing","done"} /\ decision' = "abort" /\ phase' = "end"
         /\ loaded' = source /\ a' = source
         /\ b' = IF Bug = "SkipDummyInt" /\ source = 0 THEN b ELSE source
         /\ loads' = IF Bug = "CountRollback" THEN loads+1 ELSE 1
         /\ fills' = IF Bug = "UndoFills" THEN 1 ELSE fills+1
         /\ UNCHANGED <<source,asleep,generation,complete>>
Commit == /\ (phase = "done" \/ (Bug = "CommitPartial" /\ phase = "writing"))
          /\ phase' = "end" /\ decision' = "commit"
          /\ UNCHANGED <<source,asleep,a,b,loaded,loads,fills,generation,complete>>
Next == Prepare \/ Start \/ Execute \/ Abort \/ Commit
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Sleeping == asleep => phase \in {"idle","refused"} /\ loads = 0 /\ fills = 0
SameAddress == generation = 0
Atomic == phase = "end" => a = loaded /\ b = loaded /\ (decision = "commit" <=> loaded = 2)
Logical == decision = "abort" => loads = 1
Physical == decision = "abort" => fills = (IF complete THEN 3 ELSE 2)
Decided == <>(phase \in {"refused","end"})
NeverAbortPartial == ~(decision = "abort" /\ ~complete)
NeverAbortDummy == ~(decision = "abort" /\ complete /\ source = 0)
NeverRefitCommit == decision # "commit"
NeverRefitSleep == phase # "refused"
=============================================================================
