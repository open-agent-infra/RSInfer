----------------------------- MODULE Publication -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES active, waiting, done, donor, data, verified, visible, op, method
vars == <<active, waiting, done, donor, data, verified, visible, op, method>>
Clients == {1,2}
Methods == {"copy","link"}
Init ==
    /\ active = {} /\ waiting = Clients /\ done = {}
    /\ donor \in {"correct","corrupt","missing"} /\ method \in Methods
    /\ data = "none" /\ verified = FALSE /\ visible = FALSE /\ op = "Init"
Start(c) ==
    /\ ~visible /\ c \in waiting /\ (active = {} \/ Bug = "TwoWriters")
    /\ waiting' = waiting \ {c} /\ active' = active \cup {c} /\ op' = "Start"
    /\ UNCHANGED <<done, donor, data, verified, visible, method>>
Write ==
    /\ active # {} /\ data = "none" /\ op' = "Write"
    /\ data' = IF method = "link" /\ donor # "missing" THEN donor ELSE "correct"
    /\ UNCHANGED <<active, waiting, done, donor, verified, visible, method>>
Unlink ==
    /\ donor # "missing" /\ donor' = "missing" /\ op' = "Unlink"
    /\ data' = IF Bug = "AliasPath" /\ method = "link" /\ visible THEN "missing" ELSE data
    /\ UNCHANGED <<active, waiting, done, verified, visible, method>>
Verify ==
    /\ active # {} /\ data # "none" /\ ~verified /\ op' = "Verify"
    /\ verified' = (data = "correct" \/ Bug = "TrustDonor")
    /\ data' = IF verified' THEN data ELSE "none"
    /\ donor' = IF verified' THEN donor ELSE "missing"
    /\ UNCHANGED <<active, waiting, done, visible, method>>
Rename ==
    /\ active # {} /\ (verified \/ Bug = "PublishEarly")
    /\ active' = {} /\ visible' = TRUE /\ done' = done \cup active /\ op' = "Rename"
    /\ UNCHANGED <<waiting, donor, data, verified, method>>
Fail ==
    /\ active # {} /\ done = {} /\ done' = active /\ active' = {} /\ op' = "Fail"
    /\ data' = "none" /\ verified' = FALSE
    /\ UNCHANGED <<waiting, donor, visible, method>>
Reuse ==
    /\ visible /\ waiting # {} /\ done' = done \cup waiting /\ waiting' = {} /\ op' = "Reuse"
    /\ UNCHANGED <<active, donor, data, verified, visible, method>>
Next == Write \/ Unlink \/ Verify \/ Rename \/ Fail \/ Reuse \/ (\E c \in Clients : Start(c))
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Exclusive == active # Clients
Atomic == visible => verified
Intact == visible => data = "correct"
Completes == <>(visible /\ done = Clients)
NeverReused == ~(op = "Reuse" /\ method = "copy")
NeverRetry == ~(op = "Rename" /\ done = Clients)
NeverLinked == ~(op = "Unlink" /\ method = "link" /\ visible /\ data = "correct")
=============================================================================
