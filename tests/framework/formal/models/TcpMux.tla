----------------------------- MODULE TcpMux -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANT Bug
\* One current producer and two successors. A data frame costs two
\* units, a close costs one. The queue is checked before quiet takeover.
P == 1..3
Limit == 5
VARIABLES cur, sent, taken, held, quiet, active, away, broken, op, who, retired, gap
v == <<cur,sent,taken,held,quiet,active,away,broken,op,who,retired,gap>>
Init == /\ cur = 1 /\ sent = [i \in P |-> 0] /\ taken = sent /\ held = 0
        /\ quiet = 0 /\ active = 0 /\ away = FALSE /\ broken = FALSE
        /\ op = "init" /\ who = 0 /\ retired = {} /\ gap = FALSE
Cost(k) == CASE k = 0 -> 0 [] k = 1 -> 2 [] OTHER -> 3
Buffer == {j \in P : j > cur /\ sent[j] > 0}
Bytes(i) == IF i > cur /\ ~broken THEN Cost(sent[i]) ELSE 0
Frame(i) ==
    LET add == IF i > cur THEN 2-sent[i] ELSE 0
        overflow == held+add > Limit /\ Bug # "NoHoldLimit"
    IN /\ sent[i] < 2 /\ sent' = [sent EXCEPT ![i] = @+1]
       /\ op' = "frame" /\ who' = i /\ broken' = overflow
       /\ held' = IF overflow /\ Bug # "KeepBroken" THEN 0 ELSE held+add
       /\ taken' = IF i = cur \/ (i < cur /\ Bug = "OldFrame")
                     THEN [taken EXCEPT ![i] = @+1] ELSE taken
       /\ retired' = IF i < cur /\ taken' # taken THEN retired \cup {0} ELSE retired
       /\ quiet' = IF i = cur THEN 0 ELSE quiet
       /\ active' = IF i = cur THEN 0 ELSE active
       /\ UNCHANGED <<cur,away,gap>>
Silence ==
    /\ active < 2 /\ op' = "poll" /\ who' = 0
    /\ active' = active+1 /\ quiet' = quiet+1
    /\ UNCHANGED <<cur,sent,taken,held,away,broken,retired,gap>>
Away ==
    /\ ~away /\ away' = TRUE /\ active' = 0 /\ op' = "away" /\ who' = 0
    /\ quiet' = IF Bug = "WallClock" THEN 2 ELSE 0
    /\ UNCHANGED <<cur,sent,taken,held,broken,retired,gap>>
Adopt(i) ==
    /\ i \in Buffer /\ (Bug = "NewestFirst" \/ \A j \in Buffer : i <= j)
    /\ (taken[cur] = 2 \/ quiet >= 2 \/ Bug = "CutIn")
    /\ cur' = i /\ op' = "adopt" /\ who' = i
    /\ retired' = retired \cup {cur}
    /\ gap' = (gap \/ (taken[cur] < 2 /\ active < 2))
    /\ taken' = [taken EXCEPT ![i] = sent[i]]
    /\ held' = held - Cost(sent[i])
    /\ quiet' = 0 /\ active' = 0
    /\ UNCHANGED <<sent,away,broken>>
Next == /\ ~broken
        /\ (Silence \/ Away \/ \E i \in P : Frame(i) \/ Adopt(i))
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Ordered == 0 \notin retired /\ \A i \in retired : i < cur
Fence == ~gap
Budget == held <= Limit
Exact == held = Bytes(2)+Bytes(3)
Contiguous == taken[cur] = sent[cur] /\ \A j \in P : taken[j] <= sent[j]
Delivered == <>(broken \/ (cur = 3 /\ taken[3] = 2))
NeverOutOfOrderArrival == ~(cur = 1 /\ sent[3] = 1 /\ sent[2] = 1)
NeverQuietTakeover == ~(cur = 2 /\ taken[1] = 0)
NeverAtLimit == held # Limit
NeverMuxBroken == ~broken
=============================================================================
