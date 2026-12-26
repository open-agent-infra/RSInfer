----------------------------- MODULE SpecBounds -----------------------------
EXTENDS Naturals, Sequences
CONSTANT Bug
\* One row, three tokens per verify, four tokens per page. A step must
\* fit both the mounted pages and the context, even at maximum acceptance.
VARIABLES host, device, pending, depth, low, high, pages, step, moved, op
v == <<host,device,pending,depth,low,high,pages,step,moved,op>>
Init == /\ host = 2 /\ device = 2 /\ pending = <<>> /\ depth = 0 /\ low = 2 /\ high = 2
        /\ pages \in 2..4 /\ step = 0 /\ moved = FALSE /\ op = "init"
Fits(x) == x+3 <= 4*pages /\ x+3 <= 13
Submit(n) ==
    LET start == IF Bug = "HostOnly" THEN host ELSE high IN
    /\ step < 4 /\ depth < 3
    /\ (start+3 <= 4*pages \/ Bug = "NoPages")
    /\ (start+3 <= 13 \/ Bug = "NoContext")
    /\ device' = device+n /\ pending' = Append(pending,n)
    /\ low' = low+(IF Bug = "OptimisticLB" THEN 2 ELSE 1)
    /\ high' = high+(IF Bug = "ShortUB" THEN 2 ELSE 3)
    /\ step' = step+1 /\ op' = "submit"
    /\ UNCHANGED <<host,pages,moved>>
Settle ==
    /\ Len(pending) > 0 /\ Bug # "StallAccept"
    /\ host' = host+Head(pending) /\ pending' = Tail(pending)
    /\ low' = host'+Len(pending') /\ high' = host'+3*Len(pending')
    /\ op' = "settle" /\ UNCHANGED <<device,step,moved,pages>>
Replace ==
    /\ ~moved /\ Len(pending) > 0 /\ moved' = TRUE /\ device' = 1 /\ host' = 1
    /\ low' = (IF Bug = "OldEnvelope" THEN low ELSE 1)
    /\ high' = (IF Bug = "OldEnvelope" THEN high ELSE 1)
    /\ op' = "replace" /\ pending' = IF Bug = "StaleCompletion" THEN pending ELSE <<>>
    /\ UNCHANGED <<step,pages>>
Next == /\ (\E n \in 1..3 : Submit(n)) \/ Settle \/ Replace
        /\ depth' = Len(pending')
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Ownership == op = "replace" => pending = <<>>
Bounds == low <= device /\ device <= high
Tight == low = host+Len(pending) /\ high = host+3*Len(pending)
Capacity == high <= 4*pages /\ high <= 13
Published == <>(pending = <<>> /\ host = device /\ (step = 4 \/ ~Fits(host)))
NeverExactPage == ~(op = "submit" /\ high = 4*pages)
NeverHostLag == ~(Len(pending) = 2 /\ high > device /\ low < device)
NeverSuperseded == ~(op = "replace" /\ step > 1)
NeverThreePending == Len(pending) < 3
NeverTightContext == ~(high = 13 /\ pages = 4)
=============================================================================
