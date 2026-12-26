----------------------------- MODULE VirtualMapping -----------------------------
EXTENDS Naturals
CONSTANT Bug
\* Two overlapping views of a prefix. Only mapping charges the device.
VARIABLES mapped, used, views, left, largest, legal, op, step
v == <<mapped,used,views,left,largest,legal,op,step>>
Limit == 6
Init == /\ mapped = 0 /\ used = 0 /\ views = {} /\ left = 0 /\ largest = 0
        /\ legal = TRUE /\ op = "init" /\ step = 0
Map(n) ==
    /\ n > 0 /\ (n + mapped <= Limit \/ Bug = "OverMap")
    /\ mapped' = mapped+n /\ used' = used+n /\ op' = "map"
    /\ UNCHANGED <<views,left,largest,legal>>
View(i,k) ==
    /\ i \notin views /\ i+k <= (IF Bug = "ReserveOnly" THEN Limit ELSE mapped)
    /\ (i % 2 = 0 \/ Bug = "OddOffset") /\ views' = views \cup {i}
    /\ legal' = (legal /\ i % 2 = 0)
    /\ largest' = IF i+k > largest THEN i+k ELSE largest
    /\ left' = i /\ op' = "view" /\ UNCHANGED <<mapped,used>>
Free(i) ==
    /\ i \in views /\ views' = views \ {i} /\ op' = "free"
    /\ used' = IF Bug = "RefundView" /\ used > 0 THEN used-1 ELSE used
    /\ UNCHANGED <<mapped,left,largest,legal>>
Next == \/ /\ step < 5 /\ step' = step+1
           /\ (\E n \in 1..3 : Map(n)) \/ (\E i \in 0..Limit, k \in {0,2,4} : View(i,k) \/ Free(i))
        \/ /\ step = 5 /\ UNCHANGED step /\ \E i \in views : Free(i)
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Prefix == mapped <= Limit /\ largest <= mapped
Physical == used = mapped
Aligned == legal
Done == <>(step = 5 /\ views = {})
NeverAliased == ~(views = {0,2} /\ largest = 4)
NeverEmptyAtEnd == ~(op = "view" /\ left = mapped /\ mapped > 0)
NeverMappedAfterFree == ~(op = "free" /\ used = Limit)
=============================================================================
