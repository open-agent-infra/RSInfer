----------------------------- MODULE Flights -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANT Bug
\* Both plans for R have left on generation 1. Rank 0 is replaced once.
\* Per-stream FIFO; no ordering across ranks, or between plans and results.
VARIABLES a, b, retired, lost, held, planGen, resultGen, expect, moves, home, op, front
vars == <<a,b,retired,lost,held,planGen,resultGen,expect,moves,home,op,front>>
Epochs == 1..2
Init ==
    /\ a = 0 /\ b = 0 /\ retired = {} /\ held = TRUE /\ lost = FALSE
    /\ planGen = 1 /\ resultGen = 1 /\ expect = "none" /\ moves = 0
    /\ home = 1 /\ op = "SendBoth" /\ front = 0

Reply ==
    /\ \/ /\ a < 2 /\ moves = 0 /\ a' = a + 1 /\ b' = b /\ op' = "A"
       \/ /\ b < 2 /\ b' = b + 1 /\ a' = a /\ op' = "B"
    /\ UNCHANGED <<retired,lost,held,planGen,resultGen,expect,moves,home>>

Detect ==
    /\ moves = 0 /\ moves' = 1
    /\ op' \in {"Plans","Results"}
    /\ planGen' = IF op' = "Plans" THEN 2 ELSE 1
    /\ resultGen' = IF op' = "Results" THEN 2 ELSE 1
    /\ expect' = IF op' = "Plans" THEN "results" ELSE "plans"
    /\ lost' = (Bug # "KeepLost")
    /\ held' = (Bug # "ReapLost" /\ retired # Epochs)
    /\ home' = IF held' THEN home ELSE 0
    \* The original single-domain shortcut could remove flight 2 in isolation.
    /\ retired' = IF Bug = "SkipHead" /\ a = 1 /\ b = 0 THEN {2}
                  ELSE IF Bug = "DiscardSurvivor" THEN Epochs ELSE retired
    /\ UNCHANGED <<a,b>>

Pair ==
    /\ expect # "none" /\ op' = "Pair"
    /\ planGen' = 2 /\ resultGen' = 2 /\ expect' = "none"
    /\ moves' = IF Bug = "DoubleLoss" THEN moves + 1 ELSE moves
    /\ UNCHANGED <<a,b,retired,lost,held,home>>

Retire ==
    LET e == Cardinality(retired) + 1 IN
    /\ e \in Epochs /\ b >= e /\ (a >= e \/ (moves > 0 /\ Bug # "StrandRank"))
    /\ retired' = retired \cup {e}
    /\ held' = (~lost \/ retired' # Epochs)
    /\ home' = IF held' THEN home ELSE 0
    /\ op' = "Retire"
    /\ UNCHANGED <<a,b,lost,planGen,resultGen,expect,moves>>

New ==
    /\ retired = Epochs /\ home = 0 /\ planGen = 2
    /\ home' = planGen /\ op' = "New"
    /\ UNCHANGED <<a,b,retired,lost,held,planGen,resultGen,expect,moves>>

Next == /\ Reply \/ Detect \/ Pair \/ Retire \/ New
        /\ front' = IF 2 \in retired' THEN 2 ELSE Cardinality(retired')
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
FIFO == retired = 1..Cardinality(retired)
Barrier == \A e \in retired : b >= e /\ (a >= e \/ lost)
Held == retired # Epochs => held
Paired == moves <= 1 /\ ((planGen = resultGen) <=> (expect = "none"))
NoResurrection == moves > 0 => lost
FreshHome == home = 2 => planGen = 2 /\ retired = Epochs /\ ~held
Drained == <>(home = 2 /\ expect = "none")
NeverHole == ~(lost /\ a = 1 /\ b = 0 /\ retired = {})
NeverBothLost == ~(lost /\ a = 0 /\ b = 2 /\ retired = Epochs)
NeverResultsFirst == ~(expect = "plans" /\ retired = Epochs /\ ~held)
NeverPlansFirst == ~(expect = "results" /\ home = 2)
=============================================================================
