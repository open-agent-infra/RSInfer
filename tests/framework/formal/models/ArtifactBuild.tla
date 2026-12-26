----------------------------- MODULE ArtifactBuild -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANT Bug
\* Both builders request one key. A crash releases the descriptor, not
\* the inode. The successor sweeps only abandoned stages under that lock.
VARIABLES owner, waiting, staged, complete, published, loaded, dead, op, builds, torn
v == <<owner,waiting,staged,complete,published,loaded,dead,op,builds,torn>>
Init == /\ owner = {} /\ waiting = {1,2} /\ staged = {} /\ complete = {} /\ published = FALSE
        /\ loaded = {} /\ dead = {} /\ builds = 0 /\ op = "init" /\ torn = FALSE
Acquire(i) ==
    /\ i \in waiting /\ (owner = {} \/ Bug = "ReplaceInode")
    /\ waiting' = waiting \ {i} /\ owner' = owner \cup {i} /\ op' = "lock"
    /\ staged' = IF Bug = "NoSweep" THEN staged ELSE {}
    /\ complete' = {} /\ UNCHANGED <<published,loaded,dead,builds,torn>>
Build(i) ==
    /\ i \in owner \ staged /\ (~published \/ Bug = "BuildTwice") /\ staged' = staged \cup {i}
    /\ op' = "stage" /\ builds' = builds+1
    /\ torn' = (Bug = "PublicStage") /\ UNCHANGED <<owner,waiting,complete,published,loaded,dead>>
Link(i) ==
    /\ i \in owner \cap staged /\ i \notin complete /\ complete' = complete \cup {i}
    /\ op' = "link" /\ UNCHANGED <<owner,waiting,staged,published,loaded,dead,builds,torn>>
Publish(i) ==
    /\ i \in owner \cap complete /\ ~published /\ published' = TRUE /\ staged' = staged \ {i}
    /\ complete' = {} /\ op' = "rename"
    /\ UNCHANGED <<owner,waiting,loaded,dead,builds,torn>>
Load(i) ==
    /\ i \in owner /\ (published \/ (Bug = "LoadStage" /\ i \in complete))
    /\ owner' = owner \ {i} /\ loaded' = loaded \cup {i} /\ op' = "load"
    /\ UNCHANGED <<waiting,staged,complete,published,dead,builds,torn>>
Crash(i) ==
    /\ i \in owner /\ dead = {} /\ ~published /\ dead' = {i} /\ op' = "crash"
    /\ owner' = IF Bug = "KeepFlock" THEN owner ELSE {}
    /\ UNCHANGED <<waiting,staged,complete,published,loaded,builds,torn>>
Next == \E i \in {1,2} \ dead : Acquire(i) \/ Build(i) \/ Link(i) \/ Publish(i) \/ Load(i) \/ Crash(i)
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Exclusive == Cardinality(owner) <= 1
Atomic == ~torn /\ (loaded # {} => published)
Clean == op = "lock" => staged = {}
NoRebuild == builds <= 1+Cardinality(dead)
Available == <>(loaded # {} /\ loaded \cup dead = {1,2} /\ owner = {})
NeverShareLibrary == loaded # {1,2}
NeverCrashStage == ~(op = "crash" /\ staged # {})
NeverRebuildAfterCrash == ~(op = "load" /\ builds = 2)
=============================================================================
