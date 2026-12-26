----------------------------- MODULE HttpGate -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* A host and an HTTP loop. Each read of a different field is a separate step.
VARIABLES http, host, paused, built, entering, live, seen, admitted, cause
v == <<http,host,paused,built,entering,live,seen,admitted,cause>>
Init == /\ http = 0 /\ host = 0 /\ paused \in BOOLEAN /\ built = paused
        /\ entering = 0 /\ live = 0 /\ seen = 0 /\ admitted = FALSE /\ cause = "none"
Resume == /\ paused /\ paused' = FALSE
          /\ UNCHANGED <<http,host,built,entering,live,seen,admitted,cause>>
Arrive == /\ http = 0 /\ http' = 1 /\ entering' = IF Bug = "CountLate" THEN 0 ELSE 1
          /\ UNCHANGED <<host,paused,built,live,seen,admitted,cause>>
Check == /\ http = 1 /\ built' = (built /\ paused /\ Bug # "IgnoreBuilt")
         /\ admitted' = ((host = 0 \/ Bug = "IgnoreGate") /\ ~built')
         /\ http' = (IF admitted' THEN 2 ELSE 6) /\ entering' = IF admitted' THEN entering ELSE 0
         /\ UNCHANGED <<host,paused,live,seen,cause>>
Publish == /\ http = 2 /\ http' = 3 /\ live' = 1
           /\ UNCHANGED <<host,paused,built,entering,seen,admitted,cause>>
\* The state is visible before send returns a scheduler incarnation.
EarlyTimeout == /\ http = 3 /\ Bug = "TimeoutUnsent" /\ cause' = "Watchdog"
                /\ UNCHANGED <<http,host,paused,built,entering,live,seen,admitted>>
Leave == /\ http = 3 /\ http' = 4 /\ entering' = 0
         /\ UNCHANGED <<host,paused,built,live,seen,admitted,cause>>
End == /\ http = 4 /\ http' = 5 /\ cause' \in {"Headers","Body","Watchdog","Finish"}
       /\ UNCHANGED <<host,paused,built,entering,live,seen,admitted>>
Forget == /\ http = 5 /\ ~(Bug = "GeneratorOnly" /\ cause = "Headers")
          /\ http' = 6 /\ live' = 0
          /\ UNCHANGED <<host,paused,built,entering,seen,admitted,cause>>
Close == /\ host = 0 /\ host' = 1
         /\ UNCHANGED <<http,paused,built,entering,live,seen,admitted,cause>>
Observe == /\ host = 1 /\ host' = 2
           /\ seen' = IF Bug = "StatesFirst" THEN live ELSE entering
           /\ UNCHANGED <<http,paused,built,entering,live,admitted,cause>>
Decide == /\ host = 2
          /\ host' = IF seen + (IF Bug = "StatesFirst" THEN entering ELSE live) = 0 THEN 3 ELSE 1
          /\ UNCHANGED <<http,paused,built,entering,live,seen,admitted,cause>>
Next == Resume \/ Arrive \/ Check \/ Publish \/ EarlyTimeout \/ Leave \/ End \/ Forget \/ Close \/ Observe \/ Decide
Spec == Init /\ [][Next]_v /\ WF_v(Next) /\ WF_v(Publish) /\ WF_v(Leave) /\ WF_v(End) /\ WF_v(Forget)
        /\ WF_v(Check) /\ WF_v(Arrive) /\ WF_v(Resume)
Exclusive == host = 3 => http \notin 2..5
SentFirst == cause = "Watchdog" => http # 3
Paused == paused => ~admitted
Drains == <>(host = 3 /\ http = 6)
NeverGateHandoff == ~(host = 2 /\ seen = 1 /\ http = 4)
NeverRefused == ~(host = 3 /\ http = 6 /\ ~admitted)
NeverHeaderDrop == ~(host = 3 /\ cause = "Headers")
NeverTimeoutDrop == ~(host = 3 /\ cause = "Watchdog")
=============================================================================
