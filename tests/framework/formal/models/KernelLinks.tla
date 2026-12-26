----------------------------- MODULE KernelLinks -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* The same definition has an auto and a pinned consumer. Provider 1 is
\* the reference, 2 the general implementation, 3 a strict specialization.
VARIABLES impl, pin, choice, captured, stale, pinnedStale, slot, step, op
v == <<impl,pin,choice,captured,stale,pinnedStale,slot,step,op>>
Best(s) == IF 3 \in s THEN 3 ELSE IF 2 \in s THEN 2 ELSE 1
Init == /\ impl = {1} /\ pin = 1 /\ choice = 1 /\ captured = 1
        /\ stale = FALSE /\ pinnedStale = FALSE /\ slot = 1 /\ step = 0 /\ op = "init"
Change(i) ==
    /\ i \in {2,3} /\ ~(pin = i)
    /\ impl' = IF i \in impl THEN impl \ {i} ELSE impl \cup {i}
    /\ op' = IF i \in impl THEN "remove" ELSE "insert"
    /\ stale' = (stale \/ (i \in impl /\ i = choice /\ Bug # "ForgetReader")
                \/ (i \notin impl /\ Bug # "WatchSelectedOnly"))
    /\ pinnedStale' = (pinnedStale \/ Bug = "RevokePinned")
    /\ slot' = IF Bug = "FrozenSlot" THEN slot ELSE 0
    /\ UNCHANGED <<pin,choice,captured>>
Replace(i) ==
    /\ i \in impl /\ i # pin /\ pin' = i /\ op' = "replace"
    /\ pinnedStale' = (pinnedStale \/ Bug # "IgnoreCell")
    /\ UNCHANGED <<impl,choice,captured,stale,slot>>
Bind == /\ (stale \/ pinnedStale \/ slot = 0)
        /\ choice' = Best(impl) /\ slot' = Best(impl) /\ captured' = pin
        /\ stale' = FALSE /\ pinnedStale' = FALSE /\ op' = "link"
        /\ UNCHANGED <<impl,pin>>
Next == \/ /\ step < 5 /\ step' = step+1
           /\ Bind \/ (\E i \in 1..3 : Change(i) \/ Replace(i)) \/ (op' = "idle" /\
               UNCHANGED <<impl,pin,choice,captured,stale,pinnedStale,slot>>)
        \/ /\ step = 5 /\ Bug # "SkipRelink" /\ Bind /\ UNCHANGED step
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Fresh == ~stale => choice = Best(impl)
Direct == slot = 0 \/ slot = Best(impl)
Cell == ~pinnedStale => captured = pin
Independent == pin = captured /\ op = "insert" /\ step = 1 => ~pinnedStale
Finished == <>(step = 5 /\ ~stale /\ ~pinnedStale /\ slot = choice)
NeverUpgrade == ~(choice = 3 /\ impl = {1,2,3})
NeverRebind == ~(choice = 2 /\ captured = 2 /\ ~pinnedStale)
NeverFallBack == ~(op = "remove" /\ choice = 3 /\ stale)
=============================================================================
