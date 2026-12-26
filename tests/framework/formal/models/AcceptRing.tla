----------------------------- MODULE AcceptRing -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANT Bug
\* Physical slots are keyed by launch number, not the shortened length
\* of the queue after replacing row B. A owns the oldest possible read.
\* Four length buffers and events can hold at most three live results.
VARIABLES issue, pending, slots, consumed, obsolete, value, base, op, target
v == <<issue,pending,slots,consumed,obsolete,value,base,op,target>>
Slot(i) == (i-1) % 4
Oldest(i) == \A j \in pending : j >= i
Blocked == \E i \in pending : Oldest(i) /\ Slot(i) = Slot(issue+1)
Init == /\ issue = 1 /\ pending = {1} /\ slots = [i \in 0..3 |-> IF i = 0 THEN 1 ELSE 0]
        /\ consumed = {} /\ obsolete = {} /\ value = 0 /\ base = 0 /\ op = "A" /\ target = 0
Launch ==
    /\ issue < 6 /\ Cardinality(pending) < 3
    /\ (Bug = "DepthOnly" \/ ~Blocked)
    /\ issue' = issue+1 /\ pending' = pending \cup {issue'}
    /\ target' = IF Bug = "LogicalSlot" THEN Cardinality(pending) ELSE Slot(issue')
    /\ slots' = [slots EXCEPT ![target'] = issue'] /\ op' = "B"
    /\ UNCHANGED <<consumed,obsolete,value,base>>
Supersede ==
    /\ pending \ {1} # {}
    /\ pending' = IF Bug = "DiscardA" THEN {} ELSE pending \cap {1}
    /\ obsolete' = obsolete \cup (pending \ {1}) /\ op' = "supersede"
    /\ base' = 9 /\ value' = IF Bug = "StaleLength" THEN 9+1 ELSE 9
    /\ UNCHANGED <<issue,slots,consumed,target>>
Settle(i) ==
    /\ i \in pending /\ (Bug = "LastFirst" \/ Oldest(i))
    /\ pending' = pending \ {i} /\ consumed' = consumed \cup {i}
    /\ value' = IF i = 1 THEN value ELSE value+1
    /\ target' = Slot(i) /\ op' = "settle"
    /\ UNCHANGED <<issue,slots,obsolete,base>>
Next == Launch \/ Supersede \/ (\E i \in pending : Settle(i))
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Physical == /\ \A i \in pending : slots[Slot(i)] = i
            /\ (Blocked <=> (\E i \in pending : Slot(i) = Slot(issue+1)))
Conserved == pending \cup consumed \cup obsolete = 1..issue
Fresh == op = "supersede" => value = base
Ordered == \A i \in consumed, j \in pending : i < j
Complete == <>(issue = 6 /\ pending = {})
NeverBlockedWrap == ~(issue = 4 /\ pending = {1})
NeverWrappedSlot == ~(issue = 5 /\ 1 \in consumed)
NeverSupersedeTwo == ~(op = "supersede" /\ Cardinality(obsolete) >= 2)
=============================================================================
