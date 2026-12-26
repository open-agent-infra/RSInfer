----------------------------- MODULE Lease -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES phase, decision, collective, expired, answer, op, renewed, recovered
vars == <<phase, decision, collective, expired, answer, op, renewed, recovered>>
Answers == {"pending", "commit", "abort", "unknown", "silent", "stale"}
Waiting == phase \in {"prepared", "executed"}
Init ==
    /\ phase = "prepared" /\ decision = "pending" /\ collective \in BOOLEAN
    /\ expired = FALSE /\ answer = "pending" /\ op = "Init"
    /\ renewed = FALSE /\ recovered = FALSE
Execute ==
    /\ phase = "prepared" /\ decision = "pending" /\ ~expired
    /\ phase' = "executed" /\ op' = "Execute"
    /\ UNCHANGED <<decision, collective, expired, answer, renewed, recovered>>
Decide ==
    /\ phase = "executed" /\ decision = "pending"
    /\ decision' \in {"commit","abort"} /\ op' = "Decide"
    /\ UNCHANGED <<phase, collective, expired, answer, renewed, recovered>>
Expire ==
    /\ Waiting /\ ~expired /\ expired' = TRUE /\ op' = "Expire"
    /\ UNCHANGED <<phase, decision, collective, answer, renewed, recovered>>
KeepAlive ==
    /\ Waiting /\ expired /\ expired' = (Bug = "NoRenew")
    /\ renewed' = TRUE /\ op' = "KeepAlive"
    /\ UNCHANGED <<phase, decision, collective, answer, recovered>>
Query(a) ==
    /\ expired /\ a \in {decision, "unknown", "silent", "stale"}
    /\ op' = "Query" /\ answer' = a /\ expired' = FALSE
    /\ phase' = CASE a = "commit" -> IF Bug = "OpenOnQuery" THEN "open" ELSE "committed"
                  [] a = "abort" -> IF collective /\ Bug # "UndoGroup" THEN phase ELSE "aborted"
                  [] a = "pending" -> phase
                  [] OTHER -> IF phase = "prepared" \/ Bug = "PresumeAbort" THEN "aborted" ELSE phase
    /\ recovered' = (recovered \/ (phase = "executed" /\ a \in {"unknown","silent","stale","pending"}))
    /\ UNCHANGED <<decision, collective, renewed>>
Known == Query(decision)
Next == Execute \/ Decide \/ Expire \/ KeepAlive \/ (\E a \in Answers : Query(a))
\* Only once a decision exists and the lease keeps expiring do we assume
\* an eventual successful RPC. The collective abort is resolved by rebuild.
Spec == Init /\ [][Next]_vars /\ WF_vars(Expire) /\ SF_vars(Known)
Resolution == (decision = "commit" \/ (decision = "abort" /\ ~collective))
              ~> (phase \in {"committed", "aborted"})
Renewed == op = "KeepAlive" => ~expired
InDoubt == phase = "aborted" /\ answer # "abort" => ~recovered
NoGroupUndo == decision = "abort" /\ collective => phase # "aborted"
NoResume == phase # "open"
Durable == phase = "committed" => decision = "commit"
NeverQueryCommit == ~(phase = "committed" /\ recovered /\ renewed)
NeverQueryAbort == ~(phase = "aborted" /\ answer = "abort")
NeverUnknown == ~(answer = "unknown" /\ phase = "executed")
NeverCrossedAbort == ~(answer = "abort" /\ phase = "executed" /\ collective)
=============================================================================
