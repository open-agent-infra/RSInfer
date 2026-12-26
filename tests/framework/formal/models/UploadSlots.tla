----------------------------- MODULE UploadSlots -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* Follow slot zero through wraps and one ring growth. Other slots are idle.
\* A busy event can complete independently or be waited on before a wrap.
VARIABLES gen, host, device, retired, bad, free, enabled, round, op, slot
v == <<gen,host,device,retired,bad,free,enabled,round,op,slot>>
Init == /\ gen = 1 /\ host = {} /\ device = {} /\ retired = {} /\ bad = {} /\ free = {}
        /\ enabled = TRUE /\ round = 0 /\ op = "init" /\ slot = 0
Busy == host \cup device
Upload ==
    /\ enabled /\ round < 3
    /\ (gen \notin host \/ Bug = "IgnoreCopied") /\ (gen \notin device \/ Bug = "IgnoreConsumed")
    /\ slot' = gen /\ round' = round+1 /\ host' = host \cup {gen} /\ device' = device \cup {gen}
    /\ op' = IF gen \in Busy THEN "overwrite" ELSE "upload"
    /\ UNCHANGED <<gen,retired,bad,enabled,free>>
Complete(i) ==
    /\ enabled /\ slot' = i
    /\ \/ /\ i \in host /\ host' = host \ {i} /\ device' = device /\ op' = "copied"
       \/ /\ i \in device /\ device' = device \ {i} /\ host' = host /\ op' = "consumed"
    /\ UNCHANGED <<gen,free,retired,bad,enabled,round>>
Grow ==
    /\ enabled /\ gen = 1 /\ gen \in Busy
    /\ gen' = 2 /\ retired' = {1} /\ slot' = 1 /\ op' = "retire"
    /\ UNCHANGED <<free,host,device,bad,enabled,round>>
Reap ==
    /\ enabled /\ 1 \in retired /\ (1 \notin Busy \/ Bug = "FreeRetired")
    /\ free' = {1} /\ retired' = {} /\ slot' = 1 /\ op' = "reap"
    /\ UNCHANGED <<gen,host,device,bad,enabled,round>>
Poison(i) ==
    /\ enabled /\ i \in Busy /\ bad' = {i} /\ retired' = retired \ {i}
    /\ enabled' = (Bug = "RearmPoison") /\ slot' = i /\ op' = "poison"
    /\ free' = IF Bug = "DropPoison" THEN free \cup {i} ELSE free
    /\ UNCHANGED <<gen,host,device,round>>
Disable ==
    /\ enabled /\ Bug # "StayArmed" /\ enabled' = FALSE /\ op' = "disable" /\ slot' = 0
    /\ host' = {} /\ device' = IF Bug = "SkipConsumeDrain" THEN device ELSE {}
    /\ free' = free \cup retired /\ retired' = {}
    /\ UNCHANGED <<gen,bad,round>>
Next == Upload \/ Grow \/ Reap \/ Disable \/ (\E i \in 1..gen : Complete(i) \/ Poison(i))
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Both == op # "overwrite"
Pinned == free \cap Busy = {}
Isolated == bad # {} => ~enabled
Off == ~enabled /\ bad = {} => Busy = {} /\ retired = {}
Settles == <>~enabled
NeverCopyFirst == ~(op = "copied" /\ slot \in device)
NeverRetiredFailure == ~(op = "poison" /\ slot = 1 /\ gen = 2 /\ 2 \in Busy)
NeverDisableRetired == ~(op = "disable" /\ gen = 2 /\ round = 2 /\ free = {1})
NeverWrapped == ~(round = 3 /\ gen = 1)
NeverReaped == op # "reap"
=============================================================================
