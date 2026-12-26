----------------------------- MODULE ProcessRPC -----------------------------
EXTENDS Naturals
CONSTANT Bug
States == {"DECLARED", "SPAWNING", "RUNNING", "STOPPING", "STOPPED", "LOST"}
VARIABLES state, spawn, stop, host, created, checked, dead, evidence, op
vars == <<state, spawn, stop, host, created, checked, dead, evidence, op>>
Init ==
    /\ state = "DECLARED" /\ host = "registered"
    /\ spawn = "none" /\ stop = "none" /\ op = "Init"
    /\ created = FALSE /\ checked = FALSE /\ dead = FALSE /\ evidence = FALSE
Begin ==
    /\ state = "DECLARED" /\ (host # "lost" \/ Bug = "LostHost")
    /\ state' = "SPAWNING" /\ spawn' = "pending" /\ op' = "Spawn"
    /\ UNCHANGED <<stop, host, created, checked, dead, evidence>>
Create ==
    /\ spawn # "none" /\ ~created /\ created' = TRUE /\ op' = "Create"
    /\ UNCHANGED <<state, host, spawn, stop, checked, dead, evidence>>
CheckIn ==
    /\ created /\ ~dead /\ state = "SPAWNING"
    /\ checked' = TRUE /\ state' = "RUNNING" /\ op' = "CheckIn"
    /\ UNCHANGED <<spawn, stop, host, created, dead, evidence>>
SpawnReply ==
    /\ spawn = "pending" /\ op' \in {"Spawned","SpawnTimeout"}
    /\ (op' = "Spawned" => created)
    /\ spawn' = "settled"
    /\ state' = IF op' = "SpawnTimeout" /\ (state = "SPAWNING" \/ Bug = "ClobberCheckIn")
                THEN "LOST" ELSE state
    /\ UNCHANGED <<stop, host, created, checked, dead, evidence>>
Stop ==
    /\ state \in {"SPAWNING","RUNNING","LOST"} /\ stop = "none" /\ host # "lost"
    /\ state' = "STOPPING" /\ stop' = "pending" /\ op' = "Stop"
    /\ UNCHANGED <<spawn, host, created, checked, dead, evidence>>
Report ==
    /\ created /\ ~dead /\ dead' = TRUE /\ op' \in {"Heartbeat","Exited"}
    /\ evidence' = TRUE
    /\ state' = CASE state = "STOPPING" -> "STOPPED"
                  [] state \in {"SPAWNING","RUNNING"} -> "LOST"
                  [] OTHER -> state
    /\ UNCHANGED <<spawn, stop, host, created, checked>>
StopReply ==
    /\ stop = "pending" /\ op' \in {"Stopped","StopTimeout","NotYetSeen"}
    /\ (op' = "Stopped" => created) /\ (op' = "NotYetSeen" => ~created)
    /\ stop' = "settled"
    /\ dead' = (dead \/ op' = "Stopped")
    /\ evidence' = (evidence \/ op' = "Stopped")
    /\ state' = CASE op' = "Stopped" \/ state = "STOPPED" -> "STOPPED"
                  [] op' = "NotYetSeen" /\ Bug = "FutureIsStale" -> "STOPPED"
                  [] Bug = "StickStopping" -> state
                  [] OTHER -> "LOST"
    /\ UNCHANGED <<spawn, host, created, checked>>
Lose ==
    /\ host = "registered" /\ host' = "lost" /\ op' = "Lose"
    /\ state' = IF state \in {"RUNNING","SPAWNING","STOPPING"} THEN "LOST" ELSE state
    /\ UNCHANGED <<spawn, stop, created, checked, dead, evidence>>
Register ==
    /\ host = "lost" /\ host' = "rejoined" /\ op' = "Register"
    /\ state' = IF Bug = "Revive" /\ state = "LOST" THEN "RUNNING" ELSE state
    /\ UNCHANGED <<spawn, stop, created, checked, dead, evidence>>
Next == Begin \/ Create \/ CheckIn \/ SpawnReply \/ Stop \/ Report \/ StopReply \/ Lose \/ Register
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
TypeOK == state \in States
Registered == state = "SPAWNING" => host # "lost"
Truth == state = "STOPPED" => evidence /\ dead
Routing == state = "RUNNING" => checked /\ ~dead /\ stop = "none" /\ host # "lost"
CheckInWins == checked /\ ~dead /\ host = "registered" /\ stop = "none" => state = "RUNNING"
StopProgress == (state = "STOPPING") ~> (state \in {"STOPPED","LOST"})
NeverExitWins == ~(op = "StopTimeout" /\ state = "STOPPED")
NeverCheckInWins == ~(op = "SpawnTimeout" /\ state = "RUNNING")
NeverRejoined == ~(host = "rejoined" /\ state = "RUNNING")
NeverRace == ~(op = "SpawnTimeout" /\ state = "STOPPED")
=============================================================================
