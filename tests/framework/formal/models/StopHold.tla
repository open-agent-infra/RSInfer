----------------------------- MODULE StopHold -----------------------------
EXTENDS Naturals, Sequences, FiniteSets
CONSTANT Bug
Stops == {<<1,1,2>>, <<2,2>>}
Hits(s) == {i \in 1..Len(s) : \E w \in Stops :
            i+Len(w)-1 <= Len(s) /\ SubSeq(s,i,i+Len(w)-1) = w}
Earliest(s) == CHOOSE i \in Hits(s) : \A j \in Hits(s) : i <= j
Hold(s) == {n \in 0..Len(s) : \E w \in Stops :
            n < Len(w) /\ SubSeq(s,Len(s)-n+1,Len(s)) = SubSeq(w,1,n)}
MaxHold(s) == CHOOSE n \in Hold(s) : \A k \in Hold(s) : k <= n
VARIABLES raw, pending, out, final, hit, x, y, emitted, held, joined
v == <<raw,pending,out,final,hit,x,y,emitted,held,joined>>
Init == /\ raw = <<>> /\ pending = raw /\ out = raw /\ final = FALSE /\ hit = FALSE
        /\ x = 0 /\ y = 0 /\ emitted = 0 /\ held = 0 /\ joined = FALSE
Push(i,j) ==
    LET add == IF i = 0 THEN <<>> ELSE IF j = 0 THEN <<i>> ELSE <<i,j>>
        s == pending \o add
        n == IF i = 0 /\ Bug # "HoldAtEnd" THEN 0 ELSE IF Bug = "EmitPrefix" THEN 0 ELSE MaxHold(s)
        keep == IF hit' THEN 0 ELSE n
        take == IF hit' THEN Earliest(s)-(IF Bug = "ExposeStop" THEN 0 ELSE 1) ELSE Len(s)-n
    IN /\ ~final /\ ~hit /\ Len(raw)+Len(add) <= 5 /\ (i # 0 \/ j = 0)
       /\ raw' = raw \o add /\ x' = i /\ y' = j /\ final' = (i = 0)
       /\ hit' = (Hits(IF Bug = "ChunkOnly" THEN add ELSE s) # {})
       /\ joined' = (hit' /\ Hits(add) = {})
       /\ out' = out \o SubSeq(s,1,take) /\ emitted' = Len(out')
       /\ held' = keep /\ pending' = SubSeq(s,Len(s)-keep+1,Len(s))
Next == \E i,j \in 0..2 : Push(i,j)
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Stop == hit <=> Hits(raw) # {}
Prefix == hit => out = SubSeq(raw,1,Earliest(raw)-1) /\ held = 0
Lossless == ~hit => raw = out \o pending
Safe == ~hit /\ ~final => held = MaxHold(raw)
Flushed == final => held = 0
Done == <>(hit \/ final)
NeverStopJoined == ~joined
NeverPartialEnd == ~(final /\ MaxHold(raw) > 0 /\ emitted > 0)
NeverTwoHeld == held # 2
NeverFirstOfTwo == ~(hit /\ Cardinality(Hits(raw)) = 2)
=============================================================================
