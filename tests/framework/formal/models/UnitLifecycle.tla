----------------------------- MODULE UnitLifecycle -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES state, phase, active, depends, uses, target, pending, picked, failed, op
vars == <<state, phase, active, depends, uses, target, pending, picked, failed, op>>
U == 1..3
States == {"PENDING","LOADING","ACTIVE","FAILED","UNLOADING","DISPOSED"}
\* Unit 1 captures a graph. 2 uses 3, and runtime lookups can introduce
\* either of the two other edges. Edges point from user to provider.
Init ==
    /\ state = [i \in U |-> "PENDING"] /\ phase = "load" /\ active = {}
    /\ depends \in SUBSET {<<1,2>>, <<1,3>>, <<2,3>>}
    /\ uses = {} /\ target \in U /\ pending = {} /\ picked = 0
    /\ failed \in 0..3 /\ op = "Init"
Ready == {u \in U : state[u] = "PENDING" /\
                     \A v \in U : <<u,v>> \in depends => v \in active}
Ordinary == Ready \ {1}
Min(S) == CHOOSE u \in S : \A v \in S : u <= v
Users(v,S) == {u \in S : <<u,v>> \in uses}
\* Independent closure certificate: intersect all closed supersets.
Cut == {u \in active : \A S \in SUBSET active :
          (target \in S /\ (\A v \in S : Users(v,active) \subseteq S)) => u \in S}
Begin ==
    /\ phase = "load" /\ Ready # {} /\ phase' = "loading" /\ op' = "Begin"
    /\ picked' = Min(IF Ordinary = {} \/ Bug = "CaptureFirst" THEN Ready ELSE Ordinary)
    /\ state' = [state EXCEPT ![picked'] = "LOADING"]
    /\ UNCHANGED <<active, depends, uses, target, pending, failed>>
Load ==
    /\ phase = "loading" /\ phase' = "load" /\ op' = "Load"
    /\ state' = [state EXCEPT ![picked] = IF picked = failed THEN "FAILED" ELSE "ACTIVE"]
    /\ IF picked = failed
       THEN /\ active' = IF Bug = "FailedProvides" THEN active \cup {picked} ELSE active
            /\ UNCHANGED uses
       ELSE /\ active' = active \cup {picked}
            /\ \E optional \in SUBSET {v \in active : v > picked} :
                 uses' = uses \cup {e \in depends : e[1] = picked} \cup ({picked} \X optional)
    /\ UNCHANGED <<depends, target, pending, picked, failed>>
Select ==
    /\ phase = "load" /\ Ready = {} /\ op' = "Select"
    /\ phase' = "unload" /\ pending' = {target} \cap active
    /\ UNCHANGED <<state, active, depends, uses, target, picked, failed>>
Expand ==
    /\ phase = "unload"
    /\ LET edges == IF Bug = "StaticOnly" THEN depends ELSE uses
           more == {u \in active \ pending : \E v \in pending : <<u,v>> \in edges}
       IN IF more = {}
          THEN /\ phase' = "release" /\ op' = "Release" /\ UNCHANGED pending
          ELSE /\ pending' = pending \cup more /\ op' = "Expand" /\ UNCHANGED phase
    /\ UNCHANGED <<state, active, depends, uses, target, picked, failed>>
Unload ==
    /\ phase = "release" /\ pending # {} /\ phase' = "teardown" /\ op' = "Unload"
    /\ picked' = IF Bug = "ProviderFirst" /\ target \in pending THEN target
                 ELSE Min({v \in pending : Users(v,pending) = {}})
    /\ state' = [state EXCEPT ![picked'] = "UNLOADING"]
    /\ UNCHANGED <<active, depends, uses, target, pending, failed>>
Dispose ==
    /\ phase = "teardown" /\ phase' = "release" /\ op' = "Dispose"
    /\ active' = active \ {picked} /\ pending' = pending \ {picked}
    /\ state' = [state EXCEPT ![picked] = "DISPOSED"]
    /\ UNCHANGED <<depends, uses, target, picked, failed>>
Next == Begin \/ Load \/ Select \/ Expand \/ Unload \/ Dispose
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
TypeOK == state \in [U -> States]
Priority == phase = "loading" /\ picked = 1 => Ordinary = {}
Live == \A i \in active : state[i] \in {"ACTIVE","UNLOADING"}
Closure == op = "Release" /\ target \in active => pending = Cut
UsersFirst == phase = "teardown" => Users(picked,active) = {}
Settles == <>(phase = "release" /\ pending = {})
NeverCascadeUnload == ~(op = "Release" /\ pending = U /\ depends = {<<2,3>>})
NeverFailedLoad == ~(op = "Release" /\ state[3] = "FAILED" /\ state[2] = "PENDING")
=============================================================================
