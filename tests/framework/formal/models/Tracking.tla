----------------------------- MODULE Tracking -----------------------------
EXTENDS Naturals, Sequences
CONSTANT Bug
\* Tags in mem represent the physical state contents. last and prev are
\* independent software labels used by the truncated-prefix lookup.
VARIABLES d, q, sent, pos, mem, idx, nxt, last, prev, wrote, op, n, target, clash
vars == <<d,q,sent,pos,mem,idx,nxt,last,prev,wrote,op,n,target,clash>>
G == 4
Separate == 2*d > G /\ Bug # "ShareDense"
Init ==
    /\ d \in {2,3,4} /\ q = <<>> /\ sent = 0 /\ pos = 3
    /\ mem = [i \in 0..1 |-> 0] /\ idx = 1 /\ nxt = 0
    /\ last = 0 /\ prev = 0 /\ wrote = FALSE /\ op = "Prefilled"
    /\ n = 0 /\ target = 0 /\ clash = FALSE
Reserve ==
    /\ sent < 4 /\ Len(q) < 2
    /\ target' = nxt /\ q' = Append(q,nxt) /\ sent' = sent+1
    /\ nxt' = IF Separate THEN 1-nxt ELSE nxt
    /\ op' = "Reserve"
    /\ UNCHANGED <<d,pos,mem,idx,last,prev,wrote,n,clash>>
Retire ==
    /\ Len(q) > 0 /\ n' \in 1..d /\ pos' = pos + n'
    /\ q' = Tail(q) /\ target' = Head(q)
    /\ wrote' = (pos' \div G > pos \div G)
    /\ mem' = IF wrote' THEN [mem EXCEPT ![target'] = pos' - (pos' % G)] ELSE mem
    /\ clash' = (wrote' /\ wrote /\ target' = idx)
    /\ idx' = IF wrote' THEN target' ELSE idx
    /\ last' = IF Bug = "CountMiss" /\ ~wrote' THEN pos' ELSE IF wrote' THEN (pos' \div G) * G ELSE last
    /\ prev' = IF wrote' /\ (idx # target' \/ Bug = "StalePrevious") THEN last ELSE prev
    /\ nxt' = IF wrote' THEN (IF Separate THEN nxt ELSE 1-idx')
              ELSE IF nxt # target' THEN 1-idx ELSE nxt
    /\ op' = "Retire"
    /\ UNCHANGED <<d,sent>>
Next == Reserve \/ Retire
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
NoClash == ~clash
Current == mem[idx] = last
Fallback == prev = 0 \/ (prev < last /\ mem[1-idx] = prev)
Exact == last = pos - (pos % G)
Retired == <>(sent = 4 /\ q = <<>>)
NeverConsecutive == ~(op = "Retire" /\ sent = 2 /\ d = 3 /\ last = 8 /\ prev = 4 /\ q = <<>>)
NeverWide == ~(sent = 2 /\ d = 2 /\ Len(q) = 2 /\ q[1] = q[2])
NeverMissThenWrite == ~(sent = 3 /\ q = <<>> /\ last = 8 /\ prev = 0)
=============================================================================
