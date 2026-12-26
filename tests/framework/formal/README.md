# RSInfer 核心框架的有限状态验证

2026-12-26 · Tier 1 · 公开基线 `92223f6`

一次热更新可能同时遇到迟到的回执、进程换代和资源转交。这里检查三个问题。哪些单元必须重载？何时能恢复服务？旧实例退出后，谁仍有权读写资源？

用 TLA+ 描述关键交接点，用 TLC 穷举有限域内的消息和故障顺序，再把选定轨迹交给真实 Python 实现。另用独立判据检查依赖闭包、共享内存布局、权重内容和资源关闭次序。

## 验证结果

Linux CPU，Python 3.12.16，JDK 17，TLC 1.7.4，`OMP_NUM_THREADS=1`。实测并行运行 8 个 JVM，每个用例只用一个 TLC worker，固定随机种子和指纹参数。

| 范围 | 模型 | 正常配置 | 其中含活性 | 不同状态 | 变体 | 见证 | TLC 合计 | Python 测试 | Hypothesis 状态机 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 控制面、事务、进程与运行时 | 24 | 34 | 28 | 51,933 | 98 | 73 | 205 | 202 | 2 |
| IPC、内核、存储、文本与平台 | 11 | 11 | 11 | 4,563 | 59 | 37 | 107 | 122 | 3 |
| **合计** | **35** | **45** | **39** | **56,496** | **157** | **110** | **312** | **324** | **5** |

- **正常配置**全部通过。状态数累加各正常配置的 `distinct_states`，跨配置不去重。
- **变体**每次有意破坏一条规则，144 个安全性变体和 13 个活性变体全部触发指定性质。**见证**让正确模型反驳“永远到不了目标状态”的断言，110 条轨迹覆盖了提交、撤回、失效或重试等路径。
- **Python 测试**按 pytest 展开参数后的用例计数，包含 5 个状态机和 8 个 `@given` 性质函数。通用检查和协议绑定计入第一行，状态容量测试计入第二行。Hypothesis 生成的样例不重复计数。
- 两次独立运行的 `report.json` 和全部 267 份 `trace.json` 逐字节一致。全仓 Pyright 为 0 错误、0 警告，默认测试 `uv run pytest -n 8` 通过 713 项，formal 单独运行。

## 在 Linux 上复现

在仓库根目录准备好 uv、JDK 17 和支持 `-MM` 的 `c++`。测试使用 CPU、共享内存和 Linux 文件锁。

```sh
export OMP_NUM_THREADS=1
uv sync --python 3.12 --extra cpu
uv run python tests/framework/formal/run.py --bootstrap --jobs 4 --replay
```

[运行器](run.py) 首次用 `--bootstrap` 下载并校验固定版本的 TLC，缓存到 `.tools/`。也可用 `--jar` 和 `--java` 指定工具。每个用例有独立目录，结果按声明顺序写入 `.runs/report.json`。在 `.runs/<用例名>/` 查看模型、配置、`tlc.log`、`result.json` 及反例或见证的 `trace.json`。

若要核对确定性，完整运行后把第二份报告和轨迹写到独立目录。以下命令在仓库根目录执行。

```sh
runs=tests/framework/formal/.runs
uv run python tests/framework/formal/run.py --jobs 8 --output "$runs/repeat"
(
    set -e
    cd "$runs"
    cmp report.json repeat/report.json
    for trace in */trace.json; do
        cmp "$trace" "repeat/$trace"
    done
)
```

只排查一个问题时，可以给单个模型指定独立输出目录，保留完整报告供回放使用。

```sh
uv run python tests/framework/formal/run.py --module EpochPause --output tests/framework/formal/.runs/epoch
uv run pytest -q tests/framework/formal/test_progress.py --hypothesis-seed=20261226
```

完整回放需要同一版本的全部配置和轨迹。[回放工具](replay.py) 核对配置、模型和轨迹，遇到显式回边再走一圈。[异常测试](test_checker_failures.py) 覆盖超时、语法错误、旧输出、错误性质、缺失时序检查和无效回边。单个 TLC 用例默认超时 180 秒，安全性反例要求退出码 12 和指定不变量。TLC 1.7.4 报告时序违反时不列性质名，因此每个活性变体只启用一个目标，要求退出码 13 和回边或停滞证据。

[CI](../../../.github/workflows/ci.yml) 并行运行独立的 `formal` 作业。推送和范围未知时运行，PR 涉及 `engine/`、`tests/framework/`、`pyproject.toml`、`uv.lock` 或 `.github/` 时也运行。

## 模型与检查范围

每行汇总一个模型的正常状态和两类对照用例。活性列为“—”的模型专查安全性。

| 模型 | 正常配置 | 不同状态 | 变体 | 见证 | 活性性质 | 验证重点 |
|---|---:|---:|---:|---:|---|---|
| [Transaction](models/Transaction.tla) | 4 | 2,801 | 7 | 3 | `Terminates` | 两个参与者和一个可移除的旧进程。排空、持久化决定、提交确认和恢复服务依次生效 |
| [Participant](models/Participant.tla) | 5 | 3,197 | 4 | 6 | — | 两个事务 ID 交错重放。执行和撤回各至多一次，提交失败后保持隔离 |
| [SequentialTransactions](models/SequentialTransactions.tla) | 4 | 1,424 | 4 | 5 | `Terminates` | 连续两次变更，第一笔提交或撤回后仍可收到旧消息和旧回执，允许中途换代 |
| [Incarnation](models/Incarnation.tla) | 1 | 21 | 4 | 2 | — | 同一进程标识的并发启动、迟到的停止和退出报告，至多一代存活 |
| [Collective](models/Collective.tla) | 1 | 185 | 7 | 5 | `Terminates` | 两名成员的就绪凭证、统一执行、整组重建和恢复前核验 |
| [Imports](models/Imports.tla) | 1 | 11,232 | 3 | 2 | `Terminates` | 在新旧导入图中查找受影响的入口和构建模块，用正向闭合集检验反向传播结果 |
| [Impact](models/Impact.tla) | 1 | 20,096 | 5 | 2 | `Converges` | 配置、构建输入、服务和派生产物变化引发的最小重载集合、重建动作和重启等级 |
| [Staging](models/Staging.tla) | 1 | 2,672 | 3 | 2 | `Converges` | 从三个单元中选出可安全预加载的最大集合，排除参与集体通信的单元 |
| [Manifest](models/Manifest.tla) | 1 | 7,012 | 3 | 2 | `Terminates` | 同一角色的服务独占、必需服务缺失、必需环和可选环 |
| [DrainGate](models/DrainGate.tla) | 1 | 116 | 5 | 4 | `Reopens` | 前端或调度器关门，检查拒绝、等待、强制结束三种模式下的在途步和重新开放 |
| [EpochPause](models/EpochPause.tla) | 1 | 14 | 3 | 2 | `EventuallyPaused` | 重启提交和撤回恢复都要继承已完成的步号，新发出的步仍需完成 |
| [PrepareWaves](models/PrepareWaves.tla) | 1 | 20 | 4 | 3 | `Finishes` | 按目标委托构建任务，前一批完成后才可跳过构建，部分失败时通知所有已询问者 |
| [Lease](models/Lease.tla) | 1 | 260 | 4 | 4 | `Resolution` | 续租、过期和决定查询。执行后收到过期或未知回复时保持暂停 |
| [Mesh](models/Mesh.tla) | 1 | 101 | 3 | 4 | `Rendezvous` | 一到三个成员的扩缩容，旧组停止、新组会合，显式计划可以保留交集 |
| [Admission](models/Admission.tla) | 1 | 47 | 3 | 2 | `NoStarvation` | 故障优先，丢弃旧版本推导的变更，限制内部变更连续插队 |
| [Retention](models/Retention.tla) | 1 | 128 | 4 | 2 | `Completes` | 当前、准备中、最近、排队和宽限期引用，批次间新增引用与回收 |
| [Control](models/Control.tla) | 1 | 119 | 4 | 3 | `Outcome` | 控制面四项服务的自更新、迟到撤回、配置恢复和本地决定顺序 |
| [ProcessRPC](models/ProcessRPC.tla) | 1 | 383 | 5 | 4 | `StopProgress` | 启动和停止与检入、心跳、退出、超时交错，按代确认状态 |
| [Snapshots](models/Snapshots.tla) | 1 | 466 | 3 | 2 | `Collectible` | 两个读者、正在启动的进程和存活进程持有快照，最后一个引用释放后才可删除 |
| [Publication](models/Publication.tla) | 1 | 150 | 4 | 3 | `Completes` | 同一身份单写，校验后发布，失败重试和来源文件删除 |
| [UnitLifecycle](models/UnitLifecycle.tla) | 1 | 1,222 | 4 | 2 | `Settles` | 六种实例状态、捕获优先级、失败服务的可见性和按动态依赖卸载 |
| [Slices](models/Slices.tla) | 1 | 15 | 4 | 3 | `Settled` | 三个单元分片预加载，检查中断或失败后模块、服务和读取记录的清理 |
| [Config](models/Config.tla) | 1 | 32 | 4 | 2 | `Terminates` | 两个配置键原子切换，暂存值不可见，回调读取完整快照，撤回恢复旧值 |
| [Resources](models/Resources.tla) | 1 | 220 | 4 | 4 | `Outcome` | 租约跨代转交和归还，四类资源按依赖逆序关闭，关闭失败时保留后续资源 |
| [ShmRing](models/ShmRing.tla) | 1 | 1,549 | 6 | 4 | `Drained` | 四个对齐单元、四条记录和两代写端。跨尾填充、先进先出和关闭前的最后一条记录 |
| [RingOwner](models/RingOwner.tla) | 1 | 44 | 6 | 3 | `Replacement` | 读写端排他、内核锁的存活证据、崩溃接管和迟到心跳 |
| [TcpMux](models/TcpMux.tla) | 1 | 1,791 | 6 | 4 | `Delivered` | 三个生产者按代交接，检查帧序、静默时间、缓冲上限和溢出处理 |
| [Reconnect](models/Reconnect.tla) | 1 | 68 | 5 | 2 | `Reconnected` | 两个地址和两拍禁用期，握手成功后才允许写入并推进代号 |
| [RpcWaiters](models/RpcWaiters.tla) | 1 | 128 | 5 | 4 | `Returns` | 同地址长短两次调用，短调用超时保留其他等待者，延迟回复至多发送一次 |
| [KernelLinks](models/KernelLinks.tla) | 1 | 266 | 6 | 3 | `Finished` | 参照、通用和特化实现，区分自动选择与固定绑定，检查替换后的重新链接 |
| [Refit](models/Refit.tla) | 1 | 18 | 6 | 4 | `Decided` | 浮点和整数权重原地更新，半写后撤回，区分逻辑版本与物理写入次数 |
| [StopHold](models/StopHold.tla) | 1 | 92 | 4 | 4 | `Done` | 两种字符、最多五个字符。命中最早停止串，保留最长真前缀，结束时输出余串 |
| [CapturePool](models/CapturePool.tla) | 1 | 42 | 5 | 3 | `Retires` | 共享图池的捕获、汇流、发布与关闭，重试失败的重置操作 |
| [VirtualMapping](models/VirtualMapping.tla) | 1 | 525 | 4 | 3 | `Done` | 六字节保留区，按对齐前缀映射，重叠视图共享物理存储 |
| [ArtifactBuild](models/ArtifactBuild.tla) | 1 | 40 | 6 | 3 | `Available` | 两个构建者共享一个键，崩溃后清理私有目录，原子发布后才加载 |

## 从模型到实现

| 实现检查 | 具体证据 |
|---|---|
| [协议绑定](test_bindings.py) | 比对 35 个模型、运行配置、完整报告和模型副本。核对变更、进程和控制接口的消息名、版本、字段，以及共享内存头偏移、帧格式、对齐、数据类型宽度和资源关闭顺序。 |
| [规划器与清单](test_planning.py) | 三个单元的六条有向边各取缺失、必需或可选，共 729 种组合。用存在合法加载排列判定可加载性，用全部子集的交和并检查最小重载集及最大安全预加载集。 |
| [参与者](test_trace_replay.py)、[连续事务](test_sequential_transactions.py)、[协调者](test_coordinator_contract.py) | 按消息比较阶段、身份、暂停标志和单元的实际值。见证要求一致，错误轨迹要求实现偏离并满足独立断言。向 RPC 边界注入旧回执、乱序消息和丢失确认。 |
| [租约与排空](test_protocol_replay.py)、[进展](test_progress.py) | 驱动真实前端门、调度排空动作和租约到期处理。两个节点代理启动一个调度进程和两个 worker。旧进程完成第 7 步，替换进程保持空闲，检查提交和撤回后紧接着的第二次变更。 |
| [构建与扩缩容](test_waves.py)、[集体操作](test_collective.py)、[控制面](test_control_plane.py) | 穷举三个参与者分配三个构建任务的 512 种组合。破坏就绪凭证的各个字段或移除成员，验证整组重建。实际替换控制面四项服务并检查撤回顺序。 |
| [进程换代](test_incarnation.py)、[进程 RPC](test_process_rpc.py)、[快照与回收](test_storage.py) | 在进程创建和 RPC 等待点插入超时、检入和退出报告。用真实文件、BlobStore 和 SQLite 检查双读者、并发发布和 32 种保留引用组合。 |
| [单元运行时](test_unit_lifecycle.py)、[配置与资源](test_context_model.py) | 按实际取得的服务推导卸载范围，逐片中断预加载。以双键快照检查提交及撤回回调，注入关闭错误后检查已关闭资源是否构成正确顺序的前缀。 |
| [共享内存与 TCP](test_ipc_streams.py)、[重连与 RPC](test_ipc_protocol.py) | 用绝对区间队列对照 16 至 95 字节的环。子进程在读端读空后发布并退出。枚举三名生产者各两帧的 90 种交错，用真实 ZMQ 回环检查超时与取消。 |
| [内核链接](test_kernel_links.py)、[权重](test_weight_model.py)、[容量](test_holder_model.py) | 枚举四个实现的 24 种注册顺序，分别检查固定和自动选择。用真实 safetensors 验证半写撤回后的内容、地址和计数，枚举可行容量对照分配结果。 |
| [停止串](test_text_stream.py)、[平台](test_platform_model.py)、[构建](test_artifact_model.py) | 对照整串解码检查跨块、逐字节 UTF-8 的输出。对比模拟平台和 CPU 张量的地址边界，向捕获器逐点注入异常。四个并发调用者共用文件锁，编译器生成真实头文件依赖。 |

五个状态机分别为 `ConfigMachine`、`QueueModel`、`Budget`、`RingMachine` 和 `Reconcile`。它们依次检查配置可见性、排队顺序、容量预算、环形缓冲区和权重布局变化。

## 实现反例与修复

对每行选一条定向用例，在同一 Linux 环境中分别加载公开基线 `92223f6` 和修复后的 `engine/`。**35 条用例在基线全部失败，修复后全部通过。** 表中序号链接到回归函数，方括号给出本次选取的 pytest 参数，源码行号取自修复版。变体统计单独计算，部分实现问题由边界枚举或故障注入发现。

服务独占在 `engine/core/manifest/checks.py` 中对任意部署拓扑一律严格检查。[包校验](../../../deploy/pkg/verify.py) 在显式开启 `allow_multiple_models=True` 时，会按单个已安装模型拆分成独立候选 worker 角色分别调用 `check_tree`，确保核心静态检查不包含部署侧特判，且仍能捕获每个候选模型内的服务冲突与必需服务环。

| 反例 | 修复 | 位置（相对 `engine/`） | 回归 |
|---|---|---|---|
| [空闲 worker 重启后第二次变更超时](../../../doc/framework-bugs/2026-11-15-a-restarted-worker-times-out-on-pause-while-idle.md) | 首次恢复或撤回重启时继承已完成的步号，拓扑比较忽略启动步号 | [`core/change/coordinator.py:147,622–623,727,903,908`](../../../engine/core/change/coordinator.py#L147)、[`core/change/protocol.py:93–94`](../../../engine/core/change/protocol.py#L93-L94)、[`core/change/participant.py:730–731`](../../../engine/core/change/participant.py#L730-L731)、[`core/supervisor/protocol.py:43–44`](../../../engine/core/supervisor/protocol.py#L43-L44)、[`core/supervisor/supervisor.py:370–371,475–482,514–527`](../../../engine/core/supervisor/supervisor.py#L370-L371)、[`unit/runtime/host.py:245–246`](../../../engine/unit/runtime/host.py#L245-L246) | [1](test_progress.py#L193) `[False]` |
| [同一角色重复提供服务](../../../doc/framework-bugs/2026-12-26-service-collision.md) | 记录提供者，含宿主保留的服务，同角色查重 | [`core/manifest/checks.py:140–160`](../../../engine/core/manifest/checks.py#L140-L160) | [2](test_planning.py#L50) `[proc.streams@1]` |
| [必需服务相互等待](../../../doc/framework-bugs/2026-12-26-mandatory-service-cycle.md) | 按必需边检查拓扑顺序，可选边允许回退 | [`core/manifest/checks.py:145,161–176`](../../../engine/core/manifest/checks.py#L145) | [3](test_planning.py#L31) |
| [修改共享扩展却漏掉重启](../../../doc/framework-bugs/2026-12-26-native-declaration.md) | 将带 ABI 后缀的文件路径映射成导入名，统一检查、规划和运行时判定 | [`core/common/manifest.py:44–49`](../../../engine/core/common/manifest.py#L44-L49)、[`core/manifest/checks.py:260–273`](../../../engine/core/manifest/checks.py#L260-L273)、[`core/deps/planner.py:292–304`](../../../engine/core/deps/planner.py#L292-L304)、[`unit/runtime/runtime.py:736–749`](../../../engine/unit/runtime/runtime.py#L736-L749) | [4](test_planning.py#L96) `[False]` |
| [故障与内部变更交替使普通请求饥饿](../../../doc/framework-bugs/2026-12-26-fault-starves-apply.md) | 处理故障时保留已用的插队次数 | [`core/change/queue.py:58–80`](../../../engine/core/change/queue.py#L58-L80) | [5](test_progress.py#L82) `[mutant-ResetCredit]` |
| [提前到达的暂停越过排空](../../../doc/framework-bugs/2026-12-26-early-pause.md) | 必需排空完成前拒绝暂停，保留原排空回复 | [`core/change/participant.py:560–561`](../../../engine/core/change/participant.py#L560-L561) | [6](test_protocol_replay.py#L162) `[True]` |
| [旧回执推动新事务提交](../../../doc/framework-bugs/2026-12-26-stale-phase-receipt.md) | 核对排空、暂停和执行回执的类型及事务号 | [`core/change/coordinator.py:461–467`](../../../engine/core/change/coordinator.py#L461-L467) | [7](test_coordinator_contract.py#L23) `[Execute]` |
| [提交钩子失败后旧撤回解除隔离](../../../doc/framework-bugs/2026-12-26-failed-commit-abort.md) | 已隔离的事务继续拒绝撤回 | [`core/change/participant.py:750–751`](../../../engine/core/change/participant.py#L750-L751) | [8](test_trace_replay.py#L62) `[mutant-UndoCommit]` |
| [扩容时新旧成员互等](../../../doc/framework-bugs/2026-12-26-split-rank-start.md) | 把同一角色的重启和新增成员放在同一批启动 | [`core/change/coordinator.py:672–682`](../../../engine/core/change/coordinator.py#L672-L682) | [9](test_waves.py#L131) `[1-2]` |
| [旧组尚未退出就构造新组](../../../doc/framework-bugs/2026-12-26-rank-epoch-overlap.md) | 先确认所有待替换成员已停止，再启动候选 | [`core/change/coordinator.py:677–682`](../../../engine/core/change/coordinator.py#L677-L682) | [10](test_waves.py#L131) `[2-3]` |
| [缩为单成员后撤回丢失旧组约束](../../../doc/framework-bugs/2026-12-26-shrink-rollback.md) | 记录退出成员的集体通信属性，按持久化决定整组恢复 | [`core/change/coordinator.py:148,154–155,661–662`](../../../engine/core/change/coordinator.py#L148) | [11](test_waves.py#L183) `[abort-False]` |
| [旧撤回清空新事务记录](../../../doc/framework-bugs/2026-12-26-late-control-abort.md) | 核对事务号后才清除本地准备记录 | [`core/control/host.py:400–407`](../../../engine/core/control/host.py#L400-L407) | [12](test_control_plane.py#L36) `[late]` |
| [启动超时覆盖已检入状态](../../../doc/framework-bugs/2026-12-26-spawn-timeout-race.md) | 仅等待启动的记录转为失联，保留同代检入与退出证据 | [`core/supervisor/supervisor.py:405–415`](../../../engine/core/supervisor/supervisor.py#L405-L415) | [13](test_process_rpc.py#L29) `[mutant-ClobberCheckIn]` |
| [向失联主机发起启动](../../../doc/framework-bugs/2026-12-26-spawn-lost-host.md) | 重新注册前拒绝启动 | [`core/supervisor/supervisor.py:397–402`](../../../engine/core/supervisor/supervisor.py#L397-L402) | [14](test_process_rpc.py#L29) `[mutant-LostHost]` |
| [停止超时丢失退出证据或永久等待](../../../doc/framework-bugs/2026-12-26-stop-timeout-race.md) | 承认同代退出报告和心跳，缺少证据时标记失联并唤醒等待者 | [`core/supervisor/supervisor.py:206–211,441–447`](../../../engine/core/supervisor/supervisor.py#L206-L211) | [15](test_process_rpc.py#L118) `[heartbeat]` |
| [停止先于同代启动到达](../../../doc/framework-bugs/2026-12-26-stop-before-spawn.md) | 将尚未见过的代号报告为未知，避免误确认停止 | [`core/nodeagent/agent.py:365–371`](../../../engine/core/nodeagent/agent.py#L365-L371) | [16](test_process_rpc.py#L29) `[mutant-FutureIsStale]` |
| [启动期间快照被回收](../../../doc/framework-bugs/2026-12-26-prune-spawning.md) | 从异步创建前到进程登记时按运行目录保留引用 | [`core/nodeagent/agent.py:162,302,336–350`](../../../engine/core/nodeagent/agent.py#L162) | [17](test_storage.py#L35) |
| [分片预加载撤回后残留读取记录](../../../doc/framework-bugs/2026-12-26-staged-plan-reads.md) | 移除退出实例的计划读取记录，保留其他实例的依赖 | [`core/context/config.py:318–326`](../../../engine/core/context/config.py#L318-L326) | [18](test_unit_lifecycle.py#L130) `[2]` |
| [旧释放回调夺走后继的资源](../../../doc/framework-bugs/2026-12-26-stale-resource-release.md) | 仅当前所有者能解除租约 | [`core/context/resources.py:104–110`](../../../engine/core/context/resources.py#L104-L110) | [19](test_context_model.py#L87) `[mutant-ReleaseSuccessor]` |
| [同一实例以另一种关闭顺序复用资源](../../../doc/framework-bugs/2026-12-26-resource-kind-reuse.md) | 重复申请同时匹配实例和资源种类 | [`core/context/resources.py:97–100`](../../../engine/core/context/resources.py#L97-L100) | [20](test_context_model.py#L125) `[0]` |
| 写端在读空后发布最后一条记录并退出 | 报告关闭或失联前重读写指针，有新记录就继续读取 | [`core/ipc/stream.py:375–382`](../../../engine/core/ipc/stream.py#L375-L382) | [21](test_ipc_streams.py#L119) `[False]` |
| 相邻小数区间遗漏整数行 | 安装分派表时要求端点为整数 | [`core/kernels/dispatch.py:43`](../../../engine/core/kernels/dispatch.py#L43) | [22](test_kernel_links.py#L175) |
| 新增更合适的实现后旧绑定仍有效 | 自动选择记录候选集依赖，新增实现时使相关绑定失效 | [`core/kernels/unit.py:74–75,177–179`](../../../engine/core/kernels/unit.py#L74-L75) | [23](test_kernel_links.py#L120) |
| 删除定义后旧绑定仍有效 | 选择时记录定义依赖，定义变化时撤销绑定 | [`core/kernels/unit.py:95,177`](../../../engine/core/kernels/unit.py#L95) | [24](test_kernel_links.py#L163) |
| 替换公共表项后直连槽仍调用旧函数 | 将受影响的自动槽恢复为首次链接状态 | [`core/kernels/dispatch.py:30,86–88`](../../../engine/core/kernels/dispatch.py#L30)、[`core/kernels/unit.py:51–52`](../../../engine/core/kernels/unit.py#L51-L52) | [25](test_kernel_links.py#L137) |
| 内层录制异常导致外层漏记调用 | 退出嵌套录制时重新启用槽链接 | [`core/kernels/unit.py:121–124`](../../../engine/core/kernels/unit.py#L121-L124) | [26](test_kernel_links.py#L147) |
| 撤回后模拟整数权重仍是新值 | 恢复模拟权重时将非浮点张量清零 | [`core/state/weights/unit.py:168–169`](../../../engine/core/state/weights/unit.py#L168-L169) | [27](test_weight_model.py#L112) `[witness-NeverAbortDummy]` |
| 空权重布局重新分配后旧依赖仍有效 | 首次分配之后，每次布局变化都推进代号 | [`core/state/weights/unit.py:294–295`](../../../engine/core/state/weights/unit.py#L294-L295) | [28](test_weight_model.py#L96) |
| 休眠时声明两种 FP8 名称失败 | 补全元张量的类型映射 | [`core/state/weights/unit.py:38–40`](../../../engine/core/state/weights/unit.py#L38-L40) | [29](test_weight_model.py#L83) `[fp8]` |
| 捕获流等待或汇合失败后图池引用泄漏 | 把流的进入和退出纳入清理范围，汇合成功后才发布图 | [`platforms/cuda_graph/__init__.py:146–160`](../../../engine/platforms/cuda_graph/__init__.py#L146-L160) | [30](test_platform_model.py#L164) `[join]` |
| 图重置失败后再次关闭无法释放引用 | 重置成功后再取走关闭回调 | [`platforms/cuda_graph/__init__.py:103–109`](../../../engine/platforms/cuda_graph/__init__.py#L103-L109) | [31](test_platform_model.py#L183) |
| 释放映射视图错误退还物理容量 | 区分视图和自有存储，仅释放自有分配时退还容量 | [`platforms/fake/__init__.py:67,96,249–250`](../../../engine/platforms/fake/__init__.py#L67) | [32](test_platform_model.py#L68) |
| 零字节缓冲区换代后地址重复 | 每次分配至少推进一个对齐单位，物理计费不变 | [`platforms/fake/__init__.py:230`](../../../engine/platforms/fake/__init__.py#L230) | [33](test_platform_model.py#L80) |
| 未完成或失败的模拟图可被回放 | 成功退出才标为就绪，失败时清空并关闭 | [`platforms/fake/__init__.py:136,146–147,193–196`](../../../engine/platforms/fake/__init__.py#L136) | [34](test_platform_model.py#L92) |
| [相对包含路径遗漏传递头文件](../../../doc/framework-bugs/2026-12-26-relative-header-build.md) | 按编译器工作目录解析依赖，再检查声明并生成构建键 | [`platforms/torch_eager/build.py:114–118`](../../../engine/platforms/torch_eager/build.py#L114-L118) | [35](test_artifact_model.py#L89) `[True]` |

这些改动集中在静态分析、事务、进程换代、链接、构建和资源生命周期。清理计划读取记录只在实例卸载时遍历，环形缓冲区只在即将报告关闭或失联时重读指针。已链接的内核仍直接调用实现，录图沿用原有同步点。框架模块更新后需要重启引擎。

## 证明边界

- TLC 穷举表中给定的有限域。运行器关闭通用死锁检查，以显式时序性质检查进展。隔离、失败和要求恢复可以是协议允许的终态。Python 回放连接选定轨迹和可观测状态，其他性质由独立测试检查。
- 活性依赖各模型的公平性条件。例如普通变更要反复获得非故障调度机会，已发出的步要能完成，决定持久化后反复查询最终要能得到匹配回复。参与者按协议行事，持久化成功，同一主机只有一个有效节点代理，旧端点的消息与新进程隔离。
- `Mesh` 的原地保留分支使用显式测试计划，实际规划器在网格改变时替换成员。`Publication` 的硬链接分支替换了写入动作，实际发布使用复制。共享内存假设单写单读、对齐发布和 Linux 内核锁可用。
- 图捕获与集体通信故障由可控替身注入。真实设备的内存序、通信库会合、算子数值精度以及服务延迟需要独立硬件实验。
