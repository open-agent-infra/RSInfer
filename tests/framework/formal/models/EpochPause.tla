----------------------------- MODULE EpochPause -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES leader, retired, inherited, started, phase, op, issued
vars == <<leader, retired, inherited, started, phase, op, issued>>
\* 0 denotes no epoch. A replacement joins after the previous barrier at
\* epoch 1. A later Pause may race the delivery and completion of epoch 2.
Init ==
    /\ leader = 1 /\ retired = 0 /\ started = 0 /\ inherited = 0
    /\ phase = "boot" /\ op = "Init" /\ issued = FALSE
Join ==
    /\ phase = "boot" /\ phase' = "serving" /\ op' \in {"Resume", "Restore"}
    /\ inherited' = IF (Bug = "ForgetEpoch" /\ op' = "Resume") \/
                        (Bug = "ForgetRestore" /\ op' = "Restore") THEN 0 ELSE leader
    /\ UNCHANGED <<leader, retired, started, issued>>
Issue ==
    /\ phase = "serving" /\ ~issued /\ issued' = TRUE /\ op' = "Issue"
    /\ UNCHANGED <<phase, retired, started, inherited, leader>>
Start ==
    /\ issued /\ started = 0 /\ started' = 2 /\ op' = "Start"
    /\ UNCHANGED <<phase, retired, inherited, leader, issued>>
Retire ==
    /\ started > retired /\ retired' = started /\ op' = "Retire"
    /\ UNCHANGED <<phase, leader, started, inherited, issued>>
PauseLeader ==
    /\ phase = "serving" /\ phase' = "pausing" /\ op' = "Leader"
    /\ leader' = IF issued THEN 2 ELSE 1
    /\ UNCHANGED <<retired, started, inherited, issued>>
PauseFollower ==
    /\ phase = "pausing"
    /\ (retired >= leader \/ inherited >= leader \/ Bug = "SkipLag")
    /\ phase' = "paused" /\ op' = "Pause"
    /\ UNCHANGED <<leader, retired, inherited, started, issued>>
Next == Join \/ Issue \/ Start \/ Retire \/ PauseLeader \/ PauseFollower
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
CaughtUp == phase = "paused" /\ issued => retired = 2
Quiescent == phase = "paused" => retired = started
EventuallyPaused == <>(phase = "paused")
NeverIdlePause == ~(phase = "paused" /\ ~issued)
NeverBusyPause == ~(phase = "paused" /\ issued)
=============================================================================
