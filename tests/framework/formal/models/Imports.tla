----------------------------- MODULE Imports -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* Unit A's entry and build imports can follow different libraries.
\* Unit B is an independent entry. Files 4 and 5 form a possible cycle.
Nodes == 1..5
Edges == {<<1,4>>, <<2,4>>, <<3,5>>, <<4,5>>, <<5,4>>}
Roots == [a |-> {1,2}, b |-> {3}]
VARIABLES base, candidate, seed, old, new, phase, reload
vars == <<base, candidate, seed, old, new, phase, reload>>
Init ==
    /\ base \in SUBSET Edges /\ candidate \in SUBSET Edges
    /\ seed \in {{4},{5},{1,2},{3}}
    /\ old = seed /\ new = seed /\ phase = "propagate" /\ reload = {}
Importers(g,D) == D \cup {i \in Nodes : \E j \in D : <<i,j>> \in g}
Next ==
    /\ phase = "propagate"
    /\ LET a == Importers(base,old)
           b == Importers(candidate,new)
           dirty == IF Bug = "OnlyNew" THEN b ELSE a \cup b
           stop == a = old /\ b = new
       IN /\ old' = a /\ new' = b
          /\ phase' = IF stop \/ Bug = "DirectOnly" THEN "done" ELSE phase
          /\ reload' = IF phase' = "done"
                       THEN {u \in DOMAIN Roots : (IF Bug = "NoBuildRoot" THEN Roots[u] \ {2}
                                                  ELSE Roots[u]) \cap dirty # {}}
                       ELSE {}
    /\ UNCHANGED <<base, candidate, seed>>
\* A unit is unaffected iff a forward-closed set can separate its roots
\* from the changed files, independently in each version of the graph.
Separated(g,u) == \E S \in SUBSET Nodes :
    /\ Roots[u] \subseteq S /\ seed \cap S = {}
    /\ \A e \in g : e[1] \in S => e[2] \in S
Required == {u \in DOMAIN Roots : ~Separated(base,u) \/ ~Separated(candidate,u)}
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Sound == phase = "done" => Required \subseteq reload
Minimal == phase = "done" => reload \subseteq Required
Terminates == <>(phase = "done")
NeverOldOnly == ~(phase = "done" /\ reload = {"a"} /\ Separated(candidate,"a"))
NeverBuildOnly == ~(phase = "done" /\ reload = {"a"} /\ 1 \notin old \cup new)
=============================================================================
