----------------------------- MODULE RingOwner -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* Old owner, rejected duplicate, then successor. A stale heartbeat alone
\* is not an OS death certificate. A released view rejects a late beat.
VARIABLES stale, ofd, flock, phase, gen, closed, oldbeat, busy, lost, beatGen
v == <<stale,ofd,flock,phase,gen,closed,oldbeat,busy,lost,beatGen>>
Init == /\ stale = FALSE /\ ofd = TRUE /\ flock = TRUE /\ phase = "live" /\ gen = 1
        /\ closed = FALSE /\ oldbeat = FALSE /\ busy = FALSE /\ lost = FALSE /\ beatGen = 1
Stall == /\ ~stale /\ phase = "live" /\ stale' = TRUE
         /\ UNCHANGED <<ofd,flock,phase,gen,closed,oldbeat,busy,lost,beatGen>>
Try == /\ phase = "live" /\ ~busy /\ busy' = TRUE
       /\ ofd' = (Bug # "ProcessLock") /\ gen' = IF Bug = "NoFlock" /\ stale THEN 2 ELSE gen
       /\ UNCHANGED <<stale,flock,phase,closed,oldbeat,lost,beatGen>>
Observe == /\ stale /\ ~lost /\ gen = 1 /\ (~ofd \/ Bug = "StaleIsDead")
           /\ lost' = TRUE /\ UNCHANGED <<stale,ofd,flock,phase,gen,closed,oldbeat,busy,beatGen>>
BeginBeat == /\ ~oldbeat /\ phase = "live" /\ oldbeat' = TRUE
             /\ UNCHANGED <<stale,ofd,flock,phase,gen,closed,busy,lost,beatGen>>
End == /\ phase = "live" /\ phase' \in {"dead","closing"}
       /\ closed' = (phase' = "closing") /\ stale' = TRUE
       /\ ofd' = closed' /\ flock' = closed'
       /\ UNCHANGED <<gen,oldbeat,busy,lost,beatGen>>
Unmap == /\ phase = "closing" /\ phase' = "unmapped" /\ ofd' = FALSE
         /\ flock' = (Bug = "KeepLock")
         /\ UNCHANGED <<stale,gen,closed,oldbeat,busy,lost,beatGen>>
Adopt == /\ ~flock /\ gen = 1 /\ gen' = 2 /\ closed' = FALSE /\ beatGen' = 2
         /\ UNCHANGED <<stale,ofd,flock,phase,oldbeat,busy,lost>>
Late == /\ oldbeat /\ gen = 2 /\ oldbeat' = FALSE
        /\ beatGen' = (IF Bug = "LateBeat" THEN 1 ELSE beatGen) /\ closed' = (Bug = "StaleClose")
        /\ UNCHANGED <<stale,ofd,flock,phase,gen,busy,lost>>
Next == Stall \/ Try \/ Observe \/ BeginBeat \/ End \/ Unmap \/ Adopt \/ Late
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Exclusive == phase = "live" => gen = 1
LivenessProof == lost => phase # "live"
Fenced == gen = 2 => ~closed /\ beatGen = gen
Replacement == <>(gen = 2)
NeverRejectedBusy == ~(busy /\ stale /\ phase = "live")
NeverCrashTakeover == ~(phase = "dead" /\ lost /\ gen = 2)
NeverBeatRacesClose == ~(oldbeat /\ phase = "unmapped" /\ gen = 2)
=============================================================================
