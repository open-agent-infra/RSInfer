----------------------------- MODULE Mesh -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES old, new, resizable_mesh, stopped, started, checked, phase, op, rank
vars == <<old, new, resizable_mesh, stopped, started, checked, phase, op, rank>>
\* Compare a role with a coordinated in-place resize contract to the
\* shipped policy (no such capability: replace every overlapping rank).
Overlap == old \cap new
Stay == IF resizable_mesh THEN Overlap ELSE {}
overlap_stop == old \ Stay
overlap_spawn == new \ Stay
Init ==
    /\ old \in {1..1,1..2,1..3}
    /\ new \in IF old = 1..2 THEN {1..1,1..3} ELSE {1..2}
    /\ resizable_mesh \in BOOLEAN /\ stopped = {} /\ started = {} /\ checked = {}
    /\ phase = "paused" /\ op = "Init" /\ rank = 0
Stop(p) ==
    /\ phase = "paused" /\ p \in overlap_stop \ stopped
    /\ stopped' = stopped \cup {p} /\ op' = "Stop" /\ rank' = p
    /\ UNCHANGED <<old, new, resizable_mesh, started, checked, phase>>
Launch ==
    /\ phase = "paused" /\ (stopped = overlap_stop \/ Bug = "OverlapEpoch")
    /\ phase' = "starting" /\ op' = "Launch"
    /\ started' = IF Bug = "SplitBatch" /\ ~resizable_mesh THEN Overlap ELSE overlap_spawn
    /\ UNCHANGED <<old, new, resizable_mesh, stopped, checked, rank>>
Check(p) ==
    /\ phase = "starting" /\ started \cup Stay = new /\ p \in new \ checked
    /\ checked' = checked \cup {p} /\ op' = "Check" /\ rank' = p
    /\ UNCHANGED <<old, new, resizable_mesh, stopped, started, phase>>
Open ==
    /\ phase = "starting" /\ (checked = new \/ Bug = "SkipRank")
    /\ phase' = "open" /\ op' = "Open"
    /\ UNCHANGED <<old, new, resizable_mesh, stopped, started, checked, rank>>
Next == Launch \/ Open \/ (\E p \in old : Stop(p)) \/ (\E p \in new : Check(p))
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Rendezvous == <>(phase = "open")
Fenced == phase # "paused" => stopped = overlap_stop
Preserved == (stopped \cup started) \cap Stay = {}
Ready == phase = "open" => checked = new /\ started \cup Stay = new
NeverGrowth == ~(phase = "open" /\ ~resizable_mesh /\ new = 1..3)
NeverShrink == ~(phase = "open" /\ ~resizable_mesh /\ old = 1..3)
NeverInPlace == ~(phase = "open" /\ resizable_mesh /\ old = 1..3)
NeverInPlaceGrowth == ~(phase = "open" /\ resizable_mesh /\ new = 1..3)
=============================================================================
