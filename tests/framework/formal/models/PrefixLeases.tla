--------------------------- MODULE PrefixLeases ---------------------------
EXTENDS Naturals
CONSTANT Bug
\* The path has two page boundaries. A hit owns an anchor plus a distinct
\* restore-source lease. Every lease pins its path and the state of its base node.
VARIABLES anchor, borrowed, source, pins, base, kv1, kv2, s1, s2,
          tip, resident, stale, phase, op
vars == <<anchor,borrowed,source,pins,base,kv1,kv2,s1,s2,tip,resident,stale,phase,op>>
Init ==
    /\ anchor = 1 /\ borrowed = 1 /\ source = 1 /\ pins = 0 /\ base = 0
    /\ kv1 = 2 /\ kv2 = 0 /\ s1 = 2 /\ s2 = 0
    /\ tip = 1 /\ resident = {1} /\ stale = FALSE /\ phase = "Live" /\ op = "Hit"
Copy ==
    /\ source = 1 /\ source' = 0 /\ op' = "Copy"
    /\ kv1' = kv1-1 /\ s1' = IF Bug = "ForgetCopyUnlock" THEN s1 ELSE s1-1
    /\ UNCHANGED <<anchor,borrowed,pins,base,kv2,s2,tip,resident,stale,phase>>
Commit ==
    /\ anchor = 1 /\ source = 0 /\ ~stale /\ phase = "Live"
    /\ anchor' = IF Bug = "RegressAnchor" THEN 1 ELSE 2
    /\ borrowed' = 2 /\ op' = "Commit" /\ tip' = 2 /\ resident' = resident \cup {2}
    /\ kv2' = IF anchor' = 2 THEN 1 ELSE 0
    /\ s1' = IF anchor' = 2 THEN s1-1 ELSE s1
    /\ s2' = kv2'
    /\ UNCHANGED <<source,pins,base,kv1,stale,phase>>
End ==
    /\ anchor > 0 /\ source = 0 /\ anchor' = 0 /\ borrowed' = 0 /\ op' = "End"
    /\ kv1' = kv1-1 /\ kv2' = 0 /\ s1' = pins + base /\ s2' = 0
    /\ UNCHANGED <<source,pins,base,tip,resident,stale,phase>>
Pin ==
    /\ phase = "Live" /\ pins < 2 /\ 1 \in resident /\ pins' = pins+1
    /\ kv1' = kv1+1 /\ s1' = IF Bug = "PinOnce" /\ pins > 0 THEN s1 ELSE s1+1
    /\ op' = "Pin"
    /\ UNCHANGED <<anchor,borrowed,source,base,kv2,s2,tip,resident,stale,phase>>
Unpin ==
    /\ pins > 0 /\ pins' = pins-1 /\ kv1' = kv1-1 /\ s1' = s1-1 /\ op' = "Unpin"
    /\ UNCHANGED <<anchor,borrowed,source,base,kv2,s2,tip,resident,stale,phase>>
Begin ==
    /\ phase = "Live" /\ 1 \in resident /\ base = 0 /\ base' = 1 /\ op' = "Begin"
    /\ kv1' = IF Bug = "NoBaseLock" THEN kv1 ELSE kv1+1
    /\ s1' = IF Bug = "NoBaseState" THEN s1 ELSE s1+1
    /\ UNCHANGED <<anchor,borrowed,source,pins,kv2,s2,tip,resident,stale,phase>>
Finish ==
    /\ base = 1 /\ base' = 0 /\ kv1' = kv1-1 /\ s1' = s1-1
    /\ op' \in {"Restore","Discard"}
    /\ LET graft == op' = "Restore" /\ ~stale
       IN /\ resident' = IF graft THEN resident \cup {2} ELSE resident
          /\ tip' = IF graft THEN 2 ELSE tip
    /\ UNCHANGED <<anchor,borrowed,source,pins,kv2,s2,stale,phase>>
DropState ==
    /\ phase = "Live" /\ anchor = 2 /\ 1 \in resident /\ (s1 = 0 \/ Bug = "TakeLocked")
    /\ resident' = resident \ {1} /\ op' = "Drop"
    /\ UNCHANGED <<anchor,borrowed,source,pins,base,kv1,kv2,s1,s2,tip,stale,phase>>
Evict ==
    /\ phase = "Live" /\ tip > 0 /\ (IF tip = 1 THEN kv1 ELSE kv2) = 0
    /\ tip' = tip-1 /\ resident' = resident \ {tip} /\ op' = "Evict"
    /\ UNCHANGED <<anchor,borrowed,source,pins,base,kv1,kv2,s1,s2,stale,phase>>
Flush ==
    /\ phase = "Live" /\ phase' = "Stale" /\ stale' = TRUE /\ op' = "Flush"
    /\ UNCHANGED <<anchor,borrowed,source,pins,base,kv1,kv2,s1,s2,tip,resident>>
Clear ==
    /\ phase = "Stale" /\ (kv1 = 0 \/ Bug = "EarlyClear") /\ Bug # "NeverClear"
    /\ phase' = "Empty" /\ stale' = FALSE /\ op' = "Clear" /\ tip' = 0 /\ resident' = {}
    /\ UNCHANGED <<anchor,borrowed,source,pins,base,kv1,kv2,s1,s2>>
Next == Copy \/ Commit \/ End \/ Pin \/ Unpin \/ Begin \/ Finish \/ DropState \/ Evict \/ Flush \/ Clear
Spec == Init /\ [][Next]_vars /\ WF_vars(Flush) /\ WF_vars(Next)
Covers == borrowed <= anchor
PathLocks == kv1 = (IF anchor > 0 THEN 1 ELSE 0) + source + pins + base /\
             kv2 = (IF anchor = 2 THEN 1 ELSE 0)
NodeLocks == s1 = (IF anchor = 1 THEN 1 ELSE 0) + source + pins + base /\ s2 = kv2
Leased == (s1 > 0 => 1 \in resident) /\ (s2 > 0 => 2 \in resident) /\
          (kv1 > 0 => tip >= 1) /\ (kv2 > 0 => tip = 2)
Clears == <>(phase = "Empty")
NeverSplitLocks == ~(anchor = 2 /\ s1 = 0 /\ kv1 = 1 /\ 1 \notin resident)
NeverDeferred == ~(stale /\ base = 1 /\ pins = 2 /\ anchor = 2)
NeverFinalUnpin == ~(op = "Unpin" /\ stale /\ kv1 = 0)
NeverReloadState == ~(op = "Restore" /\ anchor = 1 /\ tip = 2 /\ ~stale)
=============================================================================
