----------------------------- MODULE Staging -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES needs, blocked, collective, early, phase, rounds
vars == <<needs, blocked, collective, early, phase, rounds>>
U == 1..3
\* Collapse required, present-optional and owner/read edges between new units.
\* Already satisfied edges are absent. Blocked includes changed imports/keys,
\* collisions and providers introduced only by the candidate reload.
Ready(S) == {u \in U \ blocked : \A v \in U : <<u,v>> \in needs => v \in S}
Init ==
    /\ needs \in SUBSET {p \in U \X U : p[1] # p[2]}
    /\ blocked \in SUBSET U /\ collective \in BOOLEAN
    /\ early = U \ blocked /\ phase = "filter" /\ rounds = 0
Next ==
    /\ phase = "filter"
    /\ LET keep == early \cap Ready(early)
           stop == keep = early \/ Bug = "OneRound" IN
       /\ early' = IF (collective /\ Bug # "StageRank") \/ Bug = "WaitAll" THEN {} ELSE keep
       /\ phase' = IF stop THEN "done" ELSE phase
    /\ rounds' = rounds + 1 /\ UNCHANGED <<needs, blocked, collective>>
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Converges == <>(phase = "done")
Safe == phase = "done" => early \subseteq Ready(early)
Maximal == ~collective => \A s \in SUBSET U : s \subseteq Ready(s) => s \subseteq early
NoCollective == phase = "done" /\ collective => early = {}
NeverCascade == ~(phase = "done" /\ ~collective /\ rounds = 3 /\ early = {})
NeverTogether == ~(phase = "done" /\ early = U /\ needs = {<<1,2>>, <<2,3>>})
=============================================================================
