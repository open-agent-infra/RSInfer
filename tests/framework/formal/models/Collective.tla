----------------------------- MODULE Collective -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANTS Peers, Bug
VARIABLES s, event
vars == <<s, event>>
Mark(op, p) == event' = [op |-> op, tx |-> p]

Init ==
    /\ event = [op |-> "Init", tx |-> 0]
    /\ s = [phase |-> "local", ready |-> {}, entered |-> FALSE, done |-> {},
            decision |-> "open", acks |-> {}, ended |-> {}, rollback |-> FALSE,
            generation |-> 1, released |-> FALSE, serving |-> 0, checked |-> {}, stale |-> {}]

Ready(p) ==
    /\ s.phase = "local" /\ p \notin s.ready
    /\ s' = [s EXCEPT !.ready = @ \cup {p}]
    /\ Mark("Ready", p)

\* Each invalid receipt represents a mismatched change, incarnation, key
\* or epoch. It fails the complete-set check before any rank may enter.
Stale(p) ==
    /\ s.phase = "local" /\ p \notin s.ready
    /\ s' = [s EXCEPT !.ready = @ \cup {p}, !.stale = @ \cup {p}]
    /\ Mark("Stale", p)

Reject ==
    /\ s.phase = "local"
    /\ s' = [s EXCEPT !.phase = "final", !.decision = "abort", !.rollback = TRUE, !.serving = 1]
    /\ Mark("Reject", 0)

Enter ==
    /\ s.phase = "local" /\ (s.ready = Peers \/ Bug = "EarlyEnter")
    /\ (s.stale = {} \/ Bug = "StaleReady")
    /\ s' = [s EXCEPT !.phase = "executing", !.entered = TRUE]
    /\ Mark("Enter", 0)

Execute(p) ==
    /\ s.phase = "executing" /\ p \notin s.done
    /\ s' = [s EXCEPT !.done = @ \cup {p}]
    /\ Mark("Execute", p)

Decide ==
    /\ s.phase = "executing" /\ s.done = Peers
    /\ s' = [s EXCEPT !.phase = "committing", !.decision = "commit"]
    /\ Mark("Decide", 0)

Ack(p) ==
    /\ s.phase = "committing" /\ p \notin s.acks
    /\ s' = [s EXCEPT !.acks = @ \cup {p}, !.released = (Bug = "EarlyFree")]
    /\ Mark("Ack", p)

Resume ==
    /\ s.phase = "committing" /\ s.acks = Peers
    /\ s' = [s EXCEPT !.phase = "final", !.released = TRUE, !.serving = 2]
    /\ Mark("Resume", 0)

Fail ==
    /\ s.phase \in {"executing", "committing"}
    /\ s' = [s EXCEPT !.phase = "revoked", !.rollback = (Bug = "CollectiveUndo"),
                      !.decision = IF s.decision = "open" THEN "abort" ELSE s.decision]
    /\ Mark("Fail", 0)

Stopped(p) ==
    /\ s.phase = "revoked" /\ p \notin s.ended
    /\ s' = [s EXCEPT !.ended = @ \cup {p}]
    /\ Mark("Stopped", p)

Restart ==
    /\ s.phase = "revoked" /\ (s.ended = Peers \/ Bug = "OverlapGroups")
    /\ s' = [s EXCEPT !.phase = "checking", !.generation = 2]
    /\ Mark("Restart", 0)

Check(p) ==
    /\ s.phase = "checking" /\ p \notin s.checked
    /\ s' = [s EXCEPT !.checked = @ \cup {p}]
    /\ Mark("Check", p)

Reopen ==
    /\ s.phase = "checking" /\ (s.checked = Peers \/ Bug = "EarlyOpen")
    /\ s' = [s EXCEPT !.phase = "final",
                      !.serving = IF s.decision = "abort" \/ Bug = "IgnoreDecision" THEN 1 ELSE 2]
    /\ Mark("Reopen", 0)

Fatal ==
    /\ s.phase \in {"revoked", "checking"}
    /\ s' = [s EXCEPT !.phase = "fatal"]
    /\ Mark("Fatal", 0)

Next == Reject \/ Enter \/ Decide \/ Resume \/ Fail \/ Restart \/ Reopen \/ Fatal
        \/ \E p \in Peers: Ready(p) \/ Stale(p) \/ Execute(p) \/ Ack(p) \/ Stopped(p) \/ Check(p)
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Terminates == <>(s.phase \in {"final", "fatal"})

TypeOK == /\ s.generation \in {1, 2} /\ s.serving \in {0, 1, 2}
          /\ s.decision \in {"open", "commit", "abort"}
          /\ s.done \subseteq Peers /\ s.acks \subseteq s.done
ReadyBarrier == s.entered => s.ready = Peers
FreshBarrier == s.entered => s.stale = {}
FatalFenced == s.phase = "fatal" => s.serving = 0
NoCollectiveRollback == s.entered => ~s.rollback
ReleaseBarrier == s.released => s.acks = Peers
FencedReplacement == s.generation = 2 => s.ended = Peers
ValidatedBeforeOpen == s.generation = 2 /\ s.serving # 0 => s.checked = Peers
DurableOutcome == s.serving # 0 => s.serving = (IF s.decision = "commit" THEN 2 ELSE 1)
NeverLocalAbort == ~s.rollback
NeverFatal == s.phase # "fatal"
NeverNormalCommit == ~(s.generation = 1 /\ s.serving = 2)
NeverRestoreOld == ~(s.generation = 2 /\ s.serving = 1)
NeverRestoreNew == ~(s.generation = 2 /\ s.serving = 2)
=============================================================================
