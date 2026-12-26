----------------------------- MODULE PrepareWaves -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANT Bug
P == 1..3
\* Same host+role+platform+environment+arch and the same build for 1,2.
\* 3 has a different target and cannot reuse 1's result.
Group(p) == IF p = 2 THEN 1 ELSE p
Builders == IF Bug = "CrossTarget" THEN {1} ELSE {1,3}
VARIABLES asked, prepared, built, phase, aborted, op, peer
vars == <<asked, prepared, built, phase, aborted, op, peer>>
Init ==
    /\ asked = {} /\ prepared = {} /\ built = {} /\ aborted = {}
    /\ phase = "start" /\ op = "Init" /\ peer = 0
First ==
    /\ phase = "start" /\ asked' = Builders /\ phase' = "first" /\ op' = "First"
    /\ UNCHANGED <<prepared, built, aborted, peer>>
Prepared(p) ==
    /\ phase \in {"first","second"} /\ p \in asked \ prepared
    /\ prepared' = prepared \cup {p}
    /\ built' = IF p \in Builders \/ Bug = "DoubleBuild" THEN built \cup {p} ELSE built
    /\ op' = "Prepared" /\ peer' = p /\ UNCHANGED <<asked, phase, aborted>>
Delegate ==
    /\ phase = "first" /\ (prepared = Builders \/ Bug = "EarlyDelegate")
    /\ asked' = P /\ phase' = "second" /\ op' = "Delegate"
    /\ UNCHANGED <<prepared, built, aborted, peer>>
Fail(p) ==
    /\ phase \in {"first","second"} /\ p \in asked \ prepared
    /\ phase' = "abort" /\ peer' = p /\ op' = "Fail"
    /\ UNCHANGED <<asked, prepared, built, aborted>>
Abort ==
    /\ phase = "abort" /\ phase' = "aborted" /\ op' = "Abort"
    /\ aborted' = IF Bug = "UndoVotesOnly" THEN prepared ELSE asked
    /\ UNCHANGED <<asked, prepared, built, peer>>
Pause ==
    /\ phase = "second" /\ prepared = P /\ phase' = "pause" /\ op' = "Pause"
    /\ UNCHANGED <<asked, prepared, built, aborted, peer>>
Next == First \/ Delegate \/ Abort \/ Pause \/ (\E p \in P : Prepared(p) \/ Fail(p))
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Finishes == <>(phase \in {"aborted","pause"})
Barrier == phase = "second" => Builders \subseteq prepared
LocalBuild == \A p \in asked \ Builders : \E q \in built : Group(q) = Group(p)
AtMostOnce == Cardinality(built) = Cardinality({Group(p) : p \in built})
AllAsked == phase = "aborted" => aborted = asked
Unanimous == phase = "pause" => prepared = P
NeverDelegated == phase # "pause"
NeverPartialFirst == ~(phase = "aborted" /\ asked = Builders /\ prepared # {})
NeverPartialSecond == ~(phase = "aborted" /\ asked = P)
=============================================================================
