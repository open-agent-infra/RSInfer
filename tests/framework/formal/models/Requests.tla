------------------------------ MODULE Requests -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANT Bug
\* One row, prompt length 2, then D=3. Send uses the largest possible
\* advance. The worker returns a concrete length only at Sample.
D == 3
Limit == 4
Prompt == 2
VARIABLES sent, done, pending, computed, actual, visible, reason, sampled,
          count, stop, previous, upto, fault, gone, op, late, good, pendingCount
vars == <<sent,done,pending,computed,actual,visible,reason,sampled,
          count,stop,previous,upto,fault,gone,op,late,good,pendingCount>>
Init ==
    /\ pendingCount = 0
    /\ sent = 0 /\ done = 0 /\ pending = {} /\ computed = 0 /\ actual = 0
    /\ visible = 0 /\ reason = "" /\ sampled = FALSE /\ count = 0 /\ stop = 0
    /\ previous = FALSE /\ upto = 0 /\ fault = FALSE /\ gone = FALSE
    /\ op = "Init" /\ late = FALSE /\ good = TRUE

Window(i) == IF i = 1 THEN Prompt ELSE D
Outstanding == IF done = sent THEN 0 ELSE Window(sent)
Send ==
    /\ ~gone /\ ~fault /\ ~sampled /\ sent - done < 2
    /\ (reason = "" \/ Bug = "SubmitFinished") /\ visible + sent - done < Limit
    /\ sent' = sent + 1 /\ op' = "Send"
    /\ previous' = (sent > done /\ Bug # "HostToken")
    /\ upto' = computed + Window(sent') + (IF Bug = "ShortReserve" THEN 0 ELSE Outstanding)
    /\ pending' = IF Bug = "ForgetPending" THEN pending ELSE pending \cup {sent'}
    /\ UNCHANGED <<done,computed,actual,visible,reason,sampled,count,stop,fault,gone,late,good>>

Cancel ==
    /\ reason = "" /\ ~sampled /\ op' = "Cancel" /\ reason' = "abort"
    /\ UNCHANGED <<sent,done,pending,computed,actual,visible,sampled,count,stop,
                   previous,upto,fault,gone,late,good>>

Sample ==
    /\ sent > done /\ ~sampled /\ ~fault /\ ~gone
    /\ count' \in (IF done = 0 THEN 0..2 ELSE 0..(D+1))
    /\ stop' \in 0..count'
    /\ fault' = IF done = 0 THEN count' # 1 /\ Bug # "BadPromptCount"
                ELSE count' \notin 1..D /\ Bug # "BadAccept"
    /\ late' = (reason # "")
    /\ op' = "Sample" /\ sampled' = TRUE
    /\ LET room == Limit - visible
           end == IF stop' > 0 THEN stop' ELSE count'
           silent == fault' \/ (late' /\ Bug # "LateOutput")
           take == IF silent THEN 0 ELSE IF end <= room THEN end ELSE room
           stopFirst == stop' > 0 /\ (stop' < room \/ (stop' = room /\ Bug # "LengthFirst"))
       IN /\ visible' = visible + take
          /\ reason' = IF fault' /\ ~late' THEN "abort" ELSE IF silent THEN reason
                       ELSE IF stopFirst THEN "stop" ELSE IF take = room THEN "length" ELSE ""
          \* Independent per-token cut: stop wins ties, and anything beyond limit is invisible.
          /\ good' = (IF late' THEN visible' = visible /\ reason' = reason
                      ELSE IF fault' THEN visible' = visible
                      ELSE IF stop' \in 1..room THEN reason' = "stop" /\ visible' = visible + stop'
                      ELSE IF count' >= room THEN reason' = "length" /\ visible' = Limit
                      ELSE reason' = "" /\ visible' = visible + count')
    /\ UNCHANGED <<sent,done,pending,computed,actual,previous,upto,gone>>

Retire ==
    /\ sent > done /\ (sampled \/ fault) /\ ~gone
    /\ done' = done + 1 /\ pending' = pending \ {done'}
    /\ actual' = actual + (IF fault THEN 0 ELSE IF done' = 1 THEN Prompt ELSE count)
    /\ computed' = computed + (IF fault \/ (late /\ Bug = "DropCompute") THEN 0
                               ELSE IF done' = 1 THEN Prompt ELSE count)
    /\ sampled' = FALSE /\ op' = "Retire"
    /\ UNCHANGED <<sent,visible,reason,count,stop,previous,upto,fault,gone,late,good>>
Reap ==
    /\ reason # "" /\ ~gone /\ (pending = {} \/ Bug = "EagerReap")
    /\ gone' = TRUE /\ op' = "Reap"
    /\ UNCHANGED <<sent,done,pending,computed,actual,visible,reason,sampled,count,
                   stop,previous,upto,fault,late,good>>
Next == /\ Send \/ Sample \/ Cancel \/ Retire \/ Reap
        /\ pendingCount' = Cardinality(pending')
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
Bijection == pending = (done+1)..sent /\ Cardinality(pending) <= 2
Terminal == op = "Send" => reason = ""
Protected == gone => reason # "" /\ done = sent
StopCut == good /\ visible <= Limit
Applied == computed = actual
ValidCount == op = "Sample" /\ ~fault => count \in (IF done = 0 THEN {1} ELSE 1..D)
Source == op = "Send" => (previous <=> sent > done + 1)
Extent == op = "Send" => upto <= Prompt + Limit + 2*D /\
          upto >= actual + Window(sent) + (IF sent = done+2 THEN Window(sent-1) ELSE 0)
Reclaimed == <>gone
NeverLateSample == ~(op = "Retire" /\ late /\ ~fault /\ reason = "stop" /\ count > 1)
NeverTie == ~(op = "Sample" /\ reason = "stop" /\ visible = Limit /\ stop = 2)
NeverTwoCanceled == ~(op = "Cancel" /\ sent = done + 2)
NeverInvalid == ~(op = "Sample" /\ done > 0 /\ fault /\ sent = done + 2)
NeverZeroPrompt == ~(op = "Sample" /\ done = 0 /\ fault /\ count = 0)
NeverWindow == ~(op = "Send" /\ previous /\ done > 0 /\ upto = computed + 2*D)
=============================================================================
