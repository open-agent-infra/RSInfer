----------------------------- MODULE Snapshots -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANT Bug
VARIABLES readers, released, pins, launch, present, busy, recent, op, who
vars == <<readers, released, pins, launch, present, busy, recent, op, who>>
Readers == {1,2}
Init ==
    /\ readers = {} /\ released = {} /\ pins = 0 /\ launch = "idle"
    /\ present = TRUE /\ busy \in BOOLEAN /\ recent \in BOOLEAN /\ op = "Init" /\ who = 0
Pin(i) ==
    /\ present /\ i \notin readers \cup released /\ readers' = readers \cup {i}
    /\ pins' = IF Bug = "BooleanPin" THEN 1 ELSE pins + 1
    /\ op' = "Pin" /\ who' = i /\ UNCHANGED <<released, launch, present, busy, recent>>
Unpin(i) ==
    /\ i \in readers /\ readers' = readers \ {i} /\ released' = released \cup {i}
    /\ pins' = pins - 1 /\ op' = "Unpin" /\ who' = i
    /\ UNCHANGED <<launch, present, busy, recent>>
Spawn ==
    /\ present /\ launch = "idle" /\ launch' = "spawning" /\ op' = "Spawn"
    /\ UNCHANGED <<readers, released, pins, present, busy, recent, who>>
Complete ==
    /\ launch = "spawning" /\ launch' \in {"live","done"} /\ op' = "Complete"
    /\ UNCHANGED <<readers, released, pins, present, busy, recent, who>>
Exit ==
    /\ launch = "live" /\ launch' = "done" /\ op' = "Exit"
    /\ UNCHANGED <<readers, released, pins, present, busy, recent, who>>
Age ==
    /\ recent \/ busy
    /\ recent' = FALSE /\ busy' = FALSE /\ op' = "Age"
    /\ UNCHANGED <<readers, released, pins, launch, present, who>>
Prune ==
    /\ present /\ pins = 0 /\ ~recent /\ (~busy \/ Bug = "BusyGC")
    /\ launch # "live" /\ (launch # "spawning" \/ Bug = "PruneSpawn")
    /\ present' = FALSE /\ op' = "Prune"
    /\ UNCHANGED <<readers, released, pins, launch, busy, recent, who>>
Next == Spawn \/ Complete \/ Exit \/ Age \/ Prune \/ (\E i \in Readers : Pin(i) \/ Unpin(i))
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Counted == pins = Cardinality(readers)
KeepReaders == (readers # {} \/ busy \/ recent) => present
KeepLaunch == launch \in {"spawning","live"} => present
Collectible == <>~present
NeverShared == ~(op = "Unpin" /\ pins = 1 /\ released # {} /\ readers # {})
NeverReclaimed == ~(~present /\ released = Readers /\ launch = "done")
=============================================================================
