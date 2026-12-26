----------------------------- MODULE Reconnect -----------------------------
EXTENDS Naturals
CONSTANT Bug
VARIABLES addr, dead, retry, up, generation, handshakes, writes, op, restored, target
v == <<addr,dead,retry,up,generation,handshakes,writes,op,restored,target>>
Init == /\ target \in {1,2} /\ addr = 1 /\ dead = 0 /\ retry = 0 /\ up = TRUE /\ generation = 1
        /\ handshakes = 1 /\ writes = 0 /\ op = "start" /\ restored = FALSE
Lose == /\ up /\ ~restored /\ addr' = 0 /\ dead' = addr /\ up' = FALSE /\ retry' = 2
        /\ op' = "abandon" /\ UNCHANGED <<generation,handshakes,writes,restored>>
Tick == /\ retry > 0 /\ Bug # "NoRetry" /\ retry' = retry-1 /\ op' = "tick"
        /\ UNCHANGED <<addr,dead,up,generation,handshakes,writes,restored>>
Connect(i) ==
    /\ addr = 0 /\ (i # dead \/ retry = 0 \/ Bug = "NoBurial")
    /\ addr' = i /\ op' = "lookup" /\ generation' = generation+(IF Bug = "CountLookup" THEN 1 ELSE 0)
    /\ UNCHANGED <<dead,retry,up,handshakes,writes,restored>>
Ready == /\ addr # 0 /\ ~up /\ up' = TRUE /\ restored' = TRUE
         /\ generation' = generation+(IF Bug = "NoCount" THEN 0 ELSE 1)
         /\ handshakes' = handshakes+1 /\ op' = "connect" /\ UNCHANGED <<addr,dead,retry,writes>>
Send == /\ (up \/ (addr # 0 /\ Bug = "EarlyWrite")) /\ writes < 2
        /\ writes' = writes+1 /\ op' = "send"
        /\ UNCHANGED <<addr,dead,retry,up,generation,handshakes,restored>>
Next == /\ Lose \/ Tick \/ Ready \/ Send \/ Connect(target)
        /\ UNCHANGED target
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Buried == op = "lookup" => addr # dead \/ retry = 0
Handshake == generation = handshakes
Connected == op = "send" => up
Reconnected == <>restored
NeverFreshEndpoint == ~(restored /\ retry > 0 /\ addr = 2)
NeverReconnectedSame == ~(restored /\ addr = 1)
=============================================================================
