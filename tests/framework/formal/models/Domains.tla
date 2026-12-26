---------------------------- MODULE Domains ----------------------------
EXTENDS Naturals
CONSTANT Bug
\* Two domains both have a prompt and the dependent decode on the wire.
\* A row has a count in its own domain; the two local row IDs are both 0.
VARIABLES left, right, done, full, void, failed, op, runs, bad, first, second, voidCode
vars == <<left,right,done,full,void,failed,op,runs,bad,first,second,voidCode>>
D == {0,1}
Code(r) == (IF 0 \in r THEN 1 ELSE 0) + (IF 1 \in r THEN 2 ELSE 0)
Init ==
    /\ left = 0 /\ right = 0 /\ done = 0 /\ full = FALSE /\ void = {}
    /\ failed = FALSE /\ op = "Overlap" /\ runs = {} /\ bad = FALSE
    /\ first = 0 /\ second = 0 /\ voidCode = 0
Answer ==
    /\ done < 2 /\ ~failed /\ op' = "Answer"
    /\ runs' \in SUBSET D
    /\ failed' = (runs' \cap void # {} /\ Bug # "AcceptVoid")
    /\ done' = IF failed' THEN done ELSE done + 1
    /\ first' = IF done = 0 THEN Code(runs') ELSE first
    /\ second' = IF done = 1 THEN Code(runs') ELSE second
    /\ LET n == IF done = 0 THEN 2 ELSE 1
           ran == IF failed' THEN {} ELSE runs'
           stay == D \ ran
       IN /\ left' = left + (IF 0 \in ran THEN n ELSE 0)
          /\ right' = right + (IF 1 \in ran \/ (Bug = "AdvanceStayed" /\ ran = {0}) THEN n ELSE 0)
          /\ void' = IF done = 0 THEN (IF Bug = "ForgetVoid" THEN {} ELSE stay) ELSE void
          /\ full' = (full \/ (stay # {} /\ Bug # "NoFull"))
          /\ bad' = (runs' \cap void # {} /\ ~failed')
Plan ==
    /\ ~failed /\ full /\ (done = 2 \/ Bug = "PlanOverFlight") /\ op # "Reset"
    /\ op' = "Reset" /\ full' = FALSE
    /\ UNCHANGED <<left,right,done,void,failed,runs,bad,first,second>>
Next == (Answer \/ Plan) /\ voidCode' = Code(void')
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
VoidMask == done = 1 /\ ~failed => void = D \ runs
Refusal == (done = 1 /\ void # {} /\ op # "Reset") => full
SafeAnswer == ~bad
ResetBarrier == op = "Reset" => done = 2
Position(k) == (IF first \in {k,3} THEN 2 ELSE 0) + (IF done = 2 /\ second \in {k,3} THEN 1 ELSE 0)
Accounted == left = Position(1) /\ right = Position(2)
Settles == <>(failed \/ (done = 2 /\ ~full))
NeverPartial == ~(op = "Reset" /\ left = 0 /\ right = 3)
NeverAllVoid == ~(op = "Reset" /\ left = 0 /\ right = 0)
NeverLateVoid == ~(failed /\ first = 1 /\ second = 3)
NeverCrossRefusal == ~(op = "Reset" /\ left = 2 /\ right = 0)
=============================================================================
