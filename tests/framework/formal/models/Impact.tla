----------------------------- MODULE Impact -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES change, deps, hooks, dirty, rebuild, rung, phase
vars == <<change, deps, hooks, dirty, rebuild, rung, phase>>
U == 1..3
\* Unit 1 is the direct reader/importer. Edges are (artifact owner, value source).
Kinds == {"entry", "build", "input", "optional", "startup", "unhooked",
          "live", "plan", "state", "native", "control", "framework"}
Esc == CASE change \in {"control", "framework"} -> 6
         [] change = "native" -> 5
         [] change = "state" -> 4
         [] change = "plan" /\ 1 \in hooks -> 3
         [] change = "live" -> 1
         [] OTHER -> 2
Seeds == IF Esc = 2 THEN {1} ELSE {}
Hit(D) == {i \in U : \E j \in D : <<i,j>> \in deps}
Needed(D) == Seeds \cup (Hit(D) \ hooks)
Actions(D) == ((Hit(D) \cup (IF change = "plan" THEN {1} ELSE {})) \cap hooks) \ D
Init ==
    /\ change \in Kinds
    /\ deps \in SUBSET {e \in U \X U : e[1] # e[2]}
    /\ hooks \in SUBSET U
    /\ dirty = {} /\ rebuild = {} /\ rung = 0 /\ phase = "plan"
Direct ==
    /\ phase = "plan"
    /\ rung' = CASE change = "live" -> 1
                 [] change = "state" -> 4
                 [] change = "native" /\ Bug # "HotNative" -> 5
                 [] change = "framework" \/ change = "control" -> 6
                 [] change = "plan" /\ 1 \in hooks -> 3
                 [] OTHER -> 2
    /\ dirty' = IF Bug = "ReloadAll" THEN U
                ELSE IF rung' # 2 \/ (Bug = "IgnoreBuild" /\ change = "build") THEN {} ELSE {1}
    /\ phase' = "propagate" /\ UNCHANGED <<change, deps, hooks, rebuild>>
Expand ==
    /\ phase = "propagate"
    /\ LET more == (Hit(dirty) \ hooks) \ dirty IN
       IF more # {} /\ ~(Bug = "SinglePass" /\ dirty # Seeds)
       THEN /\ dirty' = dirty \cup more /\ UNCHANGED <<phase, rebuild>>
       ELSE /\ phase' = "done" /\ UNCHANGED dirty
            /\ rebuild' = IF Bug = "DropRebuild" THEN {} ELSE
                         {i \in hooks \ dirty : (i = 1 /\ change = "plan") \/
                                               (\E j \in dirty : <<i,j>> \in deps)}
    /\ UNCHANGED <<change, deps, hooks, rung>>
Next == Direct \/ Expand
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Converges == <>(phase = "done")
Sound == phase = "done" => Needed(dirty) \subseteq dirty
Least == \A d \in SUBSET U : Needed(d) \subseteq d => dirty \subseteq d
ExactActions == phase = "done" => rebuild = Actions(dirty)
Escalation == phase # "plan" => rung = Esc
NeverChain == ~(phase = "done" /\ dirty = U /\ <<3,1>> \notin deps)
NeverRebuild == ~(phase = "done" /\ dirty = {1} /\ rebuild = {2,3})
=============================================================================
