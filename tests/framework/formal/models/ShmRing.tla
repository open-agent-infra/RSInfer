----------------------------- MODULE ShmRing -----------------------------
EXTENDS Naturals, Sequences
CONSTANT Bug
\* Four aligned cells, four records. The absolute wire includes padding
\* (id zero); clients see only records with their original producer tag.
C == 4
N == 4
VARIABLES h,t,wire,issued,got,gen,empty,closed,eof,split,op,n
v == <<h,t,wire,issued,got,gen,empty,closed,eof,split,op,n>>
Init == /\ h = 0 /\ t = 0 /\ wire = <<>> /\ issued = 0 /\ got = 0 /\ gen = 1
        /\ empty = FALSE /\ closed = FALSE /\ eof = FALSE /\ split = FALSE /\ op = "start" /\ n = 0
Free == C - (h-t)
Rest == C - (h % C)
Pad(k) == [size |-> k, tag |-> 0, id |-> 0]
Write(k) ==
    LET skip == IF k > Rest THEN Rest ELSE 0
        rec == [size |-> k, tag |-> gen, id |-> issued+1]
    IN /\ issued < N /\ k + (IF Bug = "FreeSkip" THEN 0 ELSE skip) <= Free
       /\ h' = h + skip + k /\ issued' = issued+1
       /\ wire' = Append(IF skip = 0 THEN wire ELSE Append(wire,Pad(skip)),rec)
       /\ op' = "write" /\ n' = k
       /\ UNCHANGED <<t,got,gen,empty,closed,eof,split>>
Padding(k) ==
    /\ issued < N /\ k > Rest /\ Rest <= Free /\ Rest+k > Free /\ Bug # "NoSplit"
    /\ h' = h+Rest /\ wire' = Append(wire,Pad(Rest)) /\ split' = TRUE
    /\ t' = IF Bug = "WriterMovesTail" THEN h' ELSE t
    /\ op' = "pad" /\ n' = k
    /\ UNCHANGED <<issued,got,gen,empty,closed,eof>>
Read ==
    /\ t < h /\ ~empty /\ wire # <<>>
    /\ LET r == Head(wire) IN
       /\ t' = t + r.size /\ wire' = Tail(wire)
       /\ got' = got + (IF r.id = 0 /\ Bug # "ExposeMark" THEN 0 ELSE 1)
       /\ op' = IF r.id = 0 THEN "skip" ELSE "read"
       /\ n' = IF Bug = "Retag" THEN gen ELSE r.tag
    /\ UNCHANGED <<h,issued,gen,empty,closed,eof,split>>
Move == /\ gen = 1 /\ issued = 2 /\ gen' = 2 /\ op' = "move"
        /\ UNCHANGED <<h,t,wire,issued,got,empty,closed,eof,split,n>>
Close == /\ issued = N /\ ~closed /\ closed' = TRUE /\ op' = "close"
         /\ UNCHANGED <<h,t,wire,issued,got,gen,empty,eof,split,n>>
Look == /\ h = t /\ ~empty /\ ~eof /\ empty' = TRUE /\ op' = "empty"
        /\ UNCHANGED <<h,t,wire,issued,got,gen,closed,eof,split,n>>
Check == /\ empty /\ (closed \/ h # t) /\ empty' = FALSE /\ op' = "check"
         /\ eof' = (closed /\ (h = t \/ Bug = "OldHead"))
         /\ UNCHANGED <<h,t,wire,issued,got,gen,closed,split,n>>
Next == (\E k \in (IF issued = N-1 THEN {C} ELSE 1..C) : Write(k) \/ Padding(k))
        \/ Read \/ Move \/ Close \/ Look \/ Check
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Bounded == t <= h /\ h <= t+C
Queue == (t = h) <=> (wire = <<>>)
Order == got <= issued /\ (wire # <<>> => Head(wire).id \in {0,got+1})
NoLostTail == eof => got = N
Tag == op = "read" => n = (IF got <= 2 THEN 1 ELSE gen)
Drained == <>eof
NeverSplitPad == ~split
NeverLateRead == ~(empty /\ closed /\ t < h)
NeverPriorProducer == ~(op = "read" /\ gen = 2 /\ n = 1)
NeverFullWrap == ~(h > C /\ h = t+C /\ split)
=============================================================================
