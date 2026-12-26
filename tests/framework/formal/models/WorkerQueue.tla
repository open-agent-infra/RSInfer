----------------------------- MODULE WorkerQueue -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANT Bug
\* Plan index 1 carries wire epoch zero (reserved by Capacity).
\* Other epochs are positive. Device finishes can be out of order.
VARIABLES taken, done, released, delivered, last, gen, told, queued, latch, pause, synced, op, proof
v == <<taken,done,released,delivered,last,gen,told,queued,latch,pause,synced,op,proof>>
Init == /\ taken = 0 /\ done = {} /\ released = 0 /\ delivered = 0 /\ last = 0
        /\ gen = 1 /\ told = 0 /\ queued = TRUE /\ latch = TRUE
        /\ pause = FALSE /\ synced = FALSE /\ op = "start" /\ proof = 0
Take == /\ taken < 3 /\ (taken-released < 2 \/ Bug = "ThirdSlot")
        /\ taken' = taken+1 /\ op' = "take"
        /\ UNCHANGED <<done,released,delivered,last,gen,told,queued,latch,pause,synced>>
Finish(i) == /\ i \in (1..taken) \ done /\ done' = done \cup {i}
             /\ op' \in {"finish","failure","resync"}
             /\ UNCHANGED <<taken,released,delivered,last,gen,told,queued,latch,pause,synced>>
Release == /\ released < taken
           /\ (released+1 \in done \/ (Bug = "ReadyFirst" /\ done \ (1..released) # {}))
           /\ released' = released+1 /\ op' = "release"
           /\ UNCHANGED <<taken,done,delivered,last,gen,told,queued,latch,pause,synced>>
Move == /\ gen = 1 /\ gen' = 2 /\ op' = "move"
        /\ UNCHANGED <<taken,done,released,delivered,last,told,queued,latch,pause,synced>>
Announce == /\ ~queued /\ told # gen /\ queued' = TRUE /\ latch' = (Bug # "ClearLatch")
            /\ op' = "announce" /\ UNCHANGED <<taken,done,released,delivered,last,gen,told,pause,synced>>
Flush == /\ queued \/ released > delivered
         /\ delivered' = IF queued THEN delivered ELSE delivered+1
         /\ last' = IF queued THEN last ELSE delivered
         /\ told' = IF queued \/ (Bug = "Sentinel" /\ delivered = 0) THEN gen ELSE told
         /\ op' = IF queued THEN "capacity" ELSE "reply"
         /\ queued' = FALSE /\ latch' = FALSE
         /\ UNCHANGED <<taken,done,released,gen,pause,synced>>
Quiesce == /\ taken = 3 /\ ~pause /\ pause' = TRUE /\ op' = "pause"
           /\ UNCHANGED <<taken,done,released,delivered,last,gen,told,queued,latch,synced>>
Sync == /\ pause /\ ~synced /\ (released = taken \/ Bug = "EarlySync")
        /\ synced' = TRUE /\ op' = "sync"
        /\ UNCHANGED <<taken,done,released,delivered,last,gen,told,queued,latch,pause>>
Next == /\ Take \/ (\E i \in 1..3 : Finish(i)) \/ Release \/ Move \/ Announce
           \/ (Flush /\ ~(Bug = "StayBlocked" /\ pause)) \/ Quiesce \/ Sync
        /\ proof' = IF op' = "capacity" THEN gen ELSE proof
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Depth == taken-released <= 2
FIFO == 1..released \subseteq done /\ delivered <= released
Latched == queued = latch
CapacityOnly == told = proof
Synchronized == synced => released = taken
Quiesced == <>(synced /\ delivered = 3 /\ last = 2 /\ told = gen /\ ~latch)
NeverFollowerFirst == ~(done = {2} /\ released = 0)
NeverReconnectAtZero == ~(op = "reply" /\ delivered = 1 /\ told < gen)
NeverWorkerBusyPause == ~(pause /\ released < taken /\ queued)
NeverSyncBacklog == ~(synced /\ delivered < released)
=============================================================================
