# RSInfer 核心框架、数据面与服务验证

2026-12-26 · Tier 1 基线 `92223f6` · Tier 2 基线 `0d49ff1`

热更新遇到进程换代或迟到的回执时，哪些单元必须重载，什么时候能恢复服务？同样的交接问题也出现在推理过程中。前一个写入者还没退出，下一步能否复用页、图输入或接受长度槽？请求从准入转入发送时，排空方会不会漏算它？

用 TLA+ 描述交接点，TLC 穷举有限域内的消息和故障顺序。Python 测试在公开实现上回放选定轨迹，并用独立的所有权、位置和内容判据检查结果。

## 验证结果

Linux CPU，Python 3.12.16，JDK 17，TLC 1.7.4，`OMP_NUM_THREADS=1`。并行运行 8 个 JVM，每个用例使用一个 TLC worker，固定随机种子和指纹参数。

| 范围 | 模型 | 正常配置 | 其中含活性 | 不同状态 | 变体 | 见证 | TLC 合计 | Python 测试 | Hypothesis 状态机 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tier 1 控制面、事务、进程与运行时 | 24 | 34 | 28 | 51,933 | 98 | 73 | 205 | 202 | 2 |
| Tier 1 IPC、内核、存储、文本与平台 | 11 | 11 | 11 | 4,563 | 59 | 37 | 107 | 122 | 3 |
| Tier 2 数据面与服务 | 21 | 21 | 21 | 6,783 | 120 | 79 | 220 | 339 | 7 |
| **合计** | **56** | **66** | **60** | **63,279** | **277** | **189** | **532** | **663** | **12** |

- 66 个正常配置全部通过。状态数累加各正常配置的 `distinct_states`，跨配置不去重。253 个安全性变体和 24 个活性变体均触发指定性质。189 个见证用正确模型反驳“永远到不了目标状态”的断言。
- Python 测试按 pytest 展开参数后的用例计数，含 12 个状态机及 12 个 `@given` 性质函数，生成样例不重复计数。通用绑定计入第一行。Tier 2 的 7 个状态机另以每个最多 300 例、每例最多 60 步、`derandomize=True` 加压，全部通过。
- 两次独立运行的 `report.json` 和 466 份 `trace.json` 逐字节一致。全仓 Pyright 为 0 错误、0 警告，默认测试通过 713 项，formal 单独运行。

## 在 Linux 上复现

在仓库根目录执行，需 uv、JDK 17、支持 `-MM` 的 C++ 编译器、共享内存和 Linux 文件锁。示例使用 CPU 版 PyTorch。

```sh
export OMP_NUM_THREADS=1
uv sync --python 3.12 --extra cpu
uv run pyright
uv run python tests/framework/formal/run.py --bootstrap --jobs 8 --replay
uv run pytest -n 8
```

[运行器](run.py) 首次用 `--bootstrap` 下载并校验 TLC，缓存到 `.tools/`。可用 `--jar` 和 `--java` 指定工具。用例按声明顺序汇总到 `.runs/report.json`，每个用例目录保留模型、配置、`tlc.log`、`result.json` 及反例或见证的 `trace.json`。

用独立目录核对确定性。先核对报告和轨迹文件集合，再逐个比较内容。

```sh
runs=tests/framework/formal/.runs
uv run python tests/framework/formal/run.py --jobs 8 --output "$runs/repeat"
(
    set -e
    cd "$runs"
    cmp report.json repeat/report.json
    test "$(printf '%s\n' */trace.json)" = "$(cd repeat && printf '%s\n' */trace.json)"
    for trace in */trace.json; do
        cmp "$trace" "repeat/$trace"
    done
)
```

<details>
<summary>单模型排查和 Tier 2 状态机加压</summary>

单模型使用独立输出目录，完整回放需要同版全部配置和轨迹。

```sh
uv run python tests/framework/formal/run.py --module AcceptRing --output tests/framework/formal/.runs/one
uv run pytest -q tests/framework/formal/test_async_spec.py --hypothesis-seed=20261226
PYTHONPATH=engine:. uv run python -u - <<'PY'
from hypothesis import settings
from hypothesis.stateful import run_state_machine_as_test
from tests.framework.formal.test_request_model import Lifecycle
from tests.framework.formal.test_pool_model import JointMachine
from tests.framework.formal.test_tree_model import TreeMachine
from tests.framework.formal.test_radix_model import LedgerMachine
from tests.framework.formal.test_worker_queue import QueueMachine
from tests.framework.formal.test_upload_model import UploadMachine
from tests.framework.formal.test_async_spec import OverlapMachine
cfg = settings(max_examples=300, stateful_step_count=60, derandomize=True, deadline=None)
for machine in (Lifecycle, JointMachine, TreeMachine, LedgerMachine, QueueMachine, UploadMachine, OverlapMachine):
    print("START", machine.__name__, cfg.max_examples, cfg.stateful_step_count, cfg.derandomize)
    run_state_machine_as_test(machine, settings=cfg)
    print("PASS", machine.__name__)
PY
```

</details>

[回放工具](replay.py) 核对配置、模型和轨迹，遇到显式回边再走一圈。[异常测试](test_checker_failures.py) 覆盖超时、语法错误、旧输出、错误性质、缺失时序检查和无效回边。单个 TLC 用例默认超时 180 秒，安全性反例要求退出码 12 和指定不变量。TLC 1.7.4 报告时序违反时不列性质名，因此每个活性变体只启用一个目标，要求退出码 13 和回边或停滞证据。

[CI](../../../.github/workflows/ci.yml) 并行运行独立的 `formal` 作业。推送和范围未知时运行，PR 涉及 `engine/`、`tests/framework/`、`pyproject.toml`、`uv.lock` 或 `.github/` 时也运行。

## Tier 2 数据面与服务的模型和实现证据

每个模型有一个含活性性质的正常配置。下表的状态数来自正常配置，最后一列链接到相应的 Python 检查。

| 模型 | 不同状态 | 变体 | 见证 | 活性性质 | 验证重点 | 实现证据 |
|---|---:|---:|---:|---|---|---|
| [Flights](models/Flights.tla) | 131 | 6 | 4 | `Drained` | 双 rank、两步在途。计划流或结果流先换代时都等幸存写入者，按序退休。 | [断开点与同轮缓冲答复](test_flights.py) |
| [Recovery](models/Recovery.tla) | 28 | 8 | 3 | `Repair` | 故障时终止请求并保留未确认写入，新身份接管后发全量计划。 | [五类故障与迟到回复](test_recovery.py) |
| [Domains](models/Domains.tla) | 29 | 5 | 4 | `Settles` | 两域可以同用本地行号 0。拒绝只影响相关域，跨域结果按实际执行记账。 | [局部拒绝和晚到样本](test_domains_model.py) |
| [Requests](models/Requests.tla) | 1,984 | 10 | 6 | `Reclaimed` | 单行、两步、草稿宽度 3。取消、停止、长度上限与回收交错。 | [逐 token 对照可见输出与已计算长度](test_request_model.py) |
| [MatchMemo](models/MatchMemo.tla) | 130 | 3 | 2 | `Reused` | 两域跨请求复用 ID 时，比对树分裂、插入、驱逐后的缓存命中。 | [将记忆结果与新查询对照](test_domains_model.py) |
| [Pool](models/Pool.tla) | 15 | 4 | 3 | `Returned` | 两次准入共享一份容量，步号 3、5 可倒序完成，旧写入者退出前保留页。 | [检查不同状态池的独占与回滚](test_pool_model.py) |
| [CapacityGate](models/CapacityGate.tla) | 366 | 8 | 5 | `Resumed` | 三种排空模式、两个 rank。等待缓存传输，收齐同代有效容量后再规划。 | [注入迟到、缺项和扩容报告](test_recovery.py) |
| [Rebase](models/Rebase.tla) | 13 | 6 | 4 | `Completes` | 新 worker 收到引用旧前缀的全量计划，丢弃旧样本，从位置 0 重试。 | [核对两次计划的位置和复制源](test_pipeline.py) |
| [Buckets](models/Buckets.tla) | 60 | 4 | 3 | `Sent` | 两域四个 rank，空步也收到计划，行数和草稿宽度按域传递。 | [枚举 30 种域宽和投机组合](test_domains_model.py) |
| [Tracking](models/Tracking.tla) | 520 | 3 | 3 | `Retired` | 两个槽、网格 4、草稿宽度 2 至 4。检查连续跨界和最后可用的检查点。 | [比较两个物理槽和回退位置](test_tracking.py) |
| [PrefixLeases](models/PrefixLeases.tla) | 305 | 8 | 4 | `Clears` | 两段前缀，分别计算路径锁与节点状态锁。最后一个读者离开后才可清空。 | [逐页和逐槽标记内容，重算租约](test_radix_model.py) |
| [WorkerQueue](models/WorkerQueue.tla) | 939 | 6 | 4 | `Quiesced` | 深度 2，设备可乱序完成。回包按序，容量重报与暂停同步相互独立。 | [逐条释放发送额度](test_worker_queue.py) |
| [BatchDelta](models/BatchDelta.tla) | 47 | 5 | 3 | `Done` | 区分 CPU 行、设备页表和上次 token，半写后要求全量修复。 | [对照逐页展开和填充行](test_batch_model.py) |
| [CommGroups](models/CommGroups.tla) | 26 | 4 | 3 | `Settled` | 组预热、发布、缩容、撤回和释放的顺序。 | [向首次集合通信注入异常](test_worker_queue.py) |
| [UploadSlots](models/UploadSlots.tla) | 193 | 7 | 5 | `Settles` | 跟踪一个槽跨回绕和扩容的复制、消费事件，隔离完成状态未知的环。 | [控制事件顺序及失败位置](test_upload_model.py) |
| [ReplayTicket](models/ReplayTicket.tla) | 93 | 6 | 5 | `Finish` | 四次准备或消费，核对依赖、对象身份、单次复用和失败后的失效。 | [穿插空步、查找、草稿调用与输出异常](test_plan_model.py) |
| [DirtyTail](models/DirtyTail.tla) | 487 | 4 | 3 | `Done` | 四行双缓冲、三次尝试。部分写入后缩批仍要清尾，成功后收紧范围。 | [核对同址跳过、复制与清零宽度](test_plan_model.py) |
| [SpecBounds](models/SpecBounds.tla) | 1,123 | 8 | 5 | `Published` | 一行、至多三步在途，每步接受 1 至 3 个 token。最大验证位置须同时落在已挂载页和上下文内。 | [枚举可能起点，检查重算与替换](test_async_spec.py) |
| [AcceptRing](models/AcceptRing.tla) | 180 | 5 | 3 | `Complete` | 四槽、六次提交。中间步被替换后，比较队首与下一槽，核对所有仍在用的槽。 | [按事件身份检查物理槽和 FIFO 结算](test_async_spec.py) |
| [HttpGate](models/HttpGate.tla) | 104 | 6 | 4 | `Drains` | 关门与登记两次读数可交错。发送确认后才可超时，断连后排空能结束。 | [ASGI 响应头、正文、超时和正常结束](test_http_model.py) |
| [SendLock](models/SendLock.tla) | 10 | 4 | 3 | `Answered` | 请求写入和代号发布共用单次发送的锁。取消在写入前生效，或在写入后补发中止。 | [双线程控制写入与取消次序](test_http_model.py) |

- [调度夹具](plane.py) 让真实 `Scheduler`、`RequestTable` 和账本交换二进制步记录。[流水线测试](test_pipeline.py) 接入 `WorkerLoop`，枚举两个 rank 各两步的 24 种完成顺序。[绑定测试](test_plane_bindings.py) 复核部署配置、步记录和服务接线。
- [树模型](test_tree_model.py) 用未压缩路径对照分裂、锁和驱逐。[页表测试](test_batch_model.py) 在 CPU 上执行[页分配函数](../../../engine/worker/batch/page_assignment.py)的索引与掩码表达式。[录图准入](test_graph_admission.py) 驱动真实 `core.plan.Unit`，覆盖预算恰好相等、超出一字节、单行探测、回放失败、依赖过期和资源只关闭一次。
- [异步解码](test_async_spec.py) 用 CPU 存储和可控事件驱动 `Speculative.decode`，比较设备位置、主机位置、跟踪索引和待结算长度。[前端夹具](serving.py) 保留流式解码器，控制发送回执。[服务绑定](test_serving_bindings.py) 检查公开字段、槽数、重试时复用编码和换代时机，并扫描热入口中的全设备同步、深拷贝和新建锁调用。

## Tier 2 实现反例与修复

只替换导入的 `engine/`，测试和依赖保持不变。以下 **28 个回归函数展开为 50 条定向用例，在 `0d49ff1` 上全部失败，在修复版上全部通过**。序号链接到回归函数，逗号分隔不同的 pytest 参数 ID。行号指向修复版。热路径影响按代码和调用检查记录，未做设备性能计时。

| 反例与修复 | 位置（相对 `engine/`） | 热路径影响 | 回归与参数 |
|---|---|---|---|
| 一个 rank 失联时过早释放幸存者的写入页。只为失联者补拒绝答复，等其他 rank。 | [`core/sched/loop.py:631–635,645–649`](../../../engine/core/sched/loop.py#L631-L635) | 复用原 FIFO，去掉故障时的发件箱过滤。 | [1](test_flights.py#L60) `True-False` |
| 同轮先读到缓存答复、再发现换代时跳过队首。让两步都走正常退休。 | [`core/sched/loop.py:631–635,645–649`](../../../engine/core/sched/loop.py#L631-L635) | 只改换代分支，不额外遍历在途队列。 | [2](test_flights.py#L107) `False` |
| 新 worker 接受引用旧前缀的全量计划。标记该域失效，丢弃旧样本并从零重算。 | [`core/sched/loop.py:628–630,681–686`](../../../engine/core/sched/loop.py#L628-L630) | 仅换代或域失效时检查。 | [3](test_pipeline.py#L93) |
| 准入失败后的重试混合了预填充和投机解码。两次决策统一优先处理提示。 | [`core/sched/loop.py:1236,1245,1254–1256`](../../../engine/core/sched/loop.py#L1236) | 在原校验循环记一位，仅混合时过滤。 | [4](test_pipeline.py#L123) |
| 提示末行缺少下一步输入。需要采样的非投机行只接受一个 token。 | [`core/sched/loop.py:835–837`](../../../engine/core/sched/loop.py#L835-L837) | 沿用逐行检查，计数异常时才查投机集合。 | [5](test_pipeline.py#L152) `False-0` |
| 新报告与上一代容量混算。提交时先清空各 rank 的报告。 | [`core/sched/drain.py:82–84`](../../../engine/core/sched/drain.py#L82-L84) | 只在提交时清理。 | [6](test_recovery.py#L122) |
| 迟到的旧身份报告缩小当前域。安装容量前先核对身份。 | [`core/sched/loop.py:532–535`](../../../engine/core/sched/loop.py#L532-L535) | 将原有身份比较移到安装前。 | [7](test_recovery.py#L135) |
| 刷新时无身份报告越过屏障。仅在刷新结束后兼容旧格式。 | [`core/sched/loop.py:534–535`](../../../engine/core/sched/loop.py#L534-L535) | 只在身份不匹配时判断空值。 | [8](test_recovery.py#L141) |
| 无效容量也会放行规划。域容量安装成功后才清除剩余等待项。 | [`core/sched/loop.py:554–567`](../../../engine/core/sched/loop.py#L554-L567) | 仅处理容量报告，刷新时更新域集合。 | [9](test_recovery.py#L232) `False` |
| 扩容过程中按旧容量拒绝新请求。刷新期间保留排队请求。 | [`core/sched/loop.py:942–944`](../../../engine/core/sched/loop.py#L942-L944) | 原长度检查将拒绝请求时多查一次集合。 | [10](test_recovery.py#L211) `False` |
| 步 5 先于步 3 退休时提前归还页。水位之外再检查最早的在途写入。 | [`core/state/alloc/pool.py:186–192`](../../../engine/core/state/alloc/pool.py#L186-L192) | 每次回收取一次队首，在原释放循环内比较。 | [11](test_pool_model.py#L45) `True` |
| 相邻验证步跨过两个边界，写进同一槽。若两倍草稿宽度超过网格，预留时就轮换槽。 | [`core/state/alloc/unit.py:186–187`](../../../engine/core/state/alloc/unit.py#L186-L187)、[`core/state/alloc/radix.py:473,696–697,765–770`](../../../engine/core/state/alloc/radix.py#L473) | 初始化时选策略，预留时按需翻转索引。 | [12](test_tracking.py#L67) |
| 未跨界的一步让回退指针指向已覆盖内容。复用未写槽，只在换槽时保留旧检查点。 | [`core/state/alloc/radix.py:766–773,790–791`](../../../engine/core/state/alloc/radix.py#L766-L773) | 退休或撤销时只更新标量。 | [13](test_tracking.py#L82) |
| 非正步号被当作新连接的容量确认。要求确实处于公告状态。 | [`core/worker/unit.py:233–234`](../../../engine/core/worker/unit.py#L233-L234) | 只在非正步号分支读标志。 | [14](test_worker_queue.py#L141) `0` |
| 页表上传半写后继续接受增量。正常步、空步均从应用增量开始进入异常处理。 | [`executors/pytorch/unit.py:292–301,308–317`](../../../engine/executors/pytorch/unit.py#L292-L301) | 沿用已有异常处理，成功路径无额外复制。 | [15](test_worker_queue.py#L172) `False-False, False-True` |
| 空步替换投机行失败后沿用旧批次。失败即标记需要全量重同步。 | [`executors/pytorch/unit.py:308–317`](../../../engine/executors/pytorch/unit.py#L308-L317) | 仅失败时失效。 | [16](test_worker_queue.py#L199) |
| 给一种状态分配槽时丢失其他跟踪种类。仅为新种类扩展表。 | [`worker/batch/unit.py:793–795`](../../../engine/worker/batch/unit.py#L793-L795) | 已存在的槽表跳过重新准备。 | [17](test_batch_model.py#L121) |
| 通信组预热异常后遗留未发布句柄。失败时销毁新设备组并抛回异常。 | [`worker/comm/unit.py:151–156`](../../../engine/worker/comm/unit.py#L151-L156) | 只在建组失败时释放。 | [18](test_worker_queue.py#L226) |
| 空步、查找或其他准备覆盖了验证布局，草稿扩展仍复用它。在入口撤销或消费旧凭据。 | [`core/plan/unit.py:173,192,203,263–264,327,343`](../../../engine/core/plan/unit.py#L173) | 清空已有引用，不增加后端准备或设备操作。 | [19](test_plan_model.py#L112) `idle, lookup, prefill, draft, chain, device, error` |
| 预填充后穿插空步或设备草稿，仍复用旧布局。同步清除预填充凭据。 | [`core/plan/unit.py:173,327,343`](../../../engine/core/plan/unit.py#L173) | 与验证凭据一起失效，仅在复用失效时重做准备。 | [20](test_plan_model.py#L162) `idle, chain, device` |
| 输出转换失败却发布扩展凭据。普通和设备验证均在转换成功后发布。 | [`core/plan/unit.py:244–247,376–378`](../../../engine/core/plan/unit.py#L244-L247) | 只调整赋值次序。 | [21](test_plan_model.py#L144) `False, True` |
| 先写入输入，第二次复制失败，缩批后残留尾行。异常时将脏区上界恢复到整桶。 | [`core/plan/graph.py:226–237,252–269,391–402,417–433,647–654`](../../../engine/core/plan/graph.py#L226-L237) | 成功时保留同址跳过，只清缩小的区间。 | [22](test_plan_model.py#L319) `verify, verify_dev, draft, draft_dev, extend` |
| 同址输入已改写，后端准备抛错。异常处理从准备阶段开始覆盖。 | [`core/plan/graph.py:226–237,252–269,391–402,417–433,551–563`](../../../engine/core/plan/graph.py#L226-L237) | 仅抛错时扩大下一次清理范围。 | [23](test_plan_model.py#L339) `verify, verify_dev, draft, draft_dev, chain` |
| 设备后端拒绝准备时同址尾行仍脏。返回前重置脏区上界。 | [`core/plan/graph.py:254–261,419–424,553–558`](../../../engine/core/plan/graph.py#L254-L261) | 只在拒绝分支赋值。 | [24](test_plan_model.py#L355) `verify_dev, draft_dev, chain` |
| 替换中间行后队列缩短，第五次写入会覆盖首个未读长度。下一槽仍归队首时走结算路径。 | [`executors/pytorch/spec.py:355–361`](../../../engine/executors/pytorch/spec.py#L355-L361) | 比较现有事件的对象身份，常数时间，无新增事件查询或同步调用。 | [25](test_async_spec.py#L216) |
| 请求从准入计数转入状态表时被漏算。先读进入数，再读状态表长度。 | [`frontend/http/api.py:119–121`](../../../engine/frontend/http/api.py#L119-L121) | 交换两次读取次序，不加锁。 | [26](test_http_model.py#L30) |
| 发送尚未确认时就超时中止。收到调度器代号后才允许看门狗终止请求。 | [`frontend/http/api.py:152–157`](../../../engine/frontend/http/api.py#L152-L157) | 后台扫描仅对超时项检查代号。 | [27](test_http_model.py#L115) |
| 响应头或正文写出时断连，生成器可能未启动或停在产出点。响应退出时兜底中止并清表。 | [`frontend/http/api.py:376–385,393–404,440–441`](../../../engine/frontend/http/api.py#L376-L385) | 仅在流退出时检查归属，每个 token 的发送路径不变。 | [28](test_http_model.py#L150) `headers, body, legacy` |

公开实现已经在部分行被替换后重算边界，并对空的 `next_tokens` 使用采样结果。这两项由[解码测试](test_async_spec.py)覆盖。传输层的 `_Send` 已在同一把锁内完成写入和代号发布。三处均保留原行为。

<details>
<summary>以四槽回绕为例复现差分</summary>

在含基线提交的仓库根目录运行。第一次 pytest 应在下一槽仍有读者时报告一次断言失败，第二次应通过。替换用例名和参数即可检查表中其他行。

```sh
(
    set -e
    mkdir -p tests/framework/formal/.runs
    base=$(mktemp -d tests/framework/formal/.runs/base.XXXXXX)
    trap 'rm -rf "$base"' EXIT
    git archive 0d49ff1 engine | tar -x -C "$base"
    case_id=tests/framework/formal/test_async_spec.py::test_superseded_middle_slots_cannot_hide_a_live_reader
    status=0
    uv run pytest -q -o "pythonpath=$base/engine ." "$case_id" || status=$?
    test "$status" -eq 1
    uv run pytest -q "$case_id"
)
```

</details>

## Tier 1 模型与检查范围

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

## Tier 1 实现证据

| 实现检查 | 具体证据 |
|---|---|
| [协议绑定](test_bindings.py) | 比对全部 56 个模型、运行配置、完整报告和模型副本。核对变更、进程和控制接口的消息名、版本、字段，以及共享内存头偏移、帧格式、对齐、数据类型宽度和资源关闭顺序。 |
| [规划器与清单](test_planning.py) | 三个单元的六条有向边各取缺失、必需或可选，共 729 种组合。用存在合法加载排列判定可加载性，用全部子集的交和并检查最小重载集及最大安全预加载集。 |
| [参与者](test_trace_replay.py)、[连续事务](test_sequential_transactions.py)、[协调者](test_coordinator_contract.py) | 按消息比较阶段、身份、暂停标志和单元的实际值。见证要求一致，错误轨迹要求实现偏离并满足独立断言。向 RPC 边界注入旧回执、乱序消息和丢失确认。 |
| [租约与排空](test_protocol_replay.py)、[进展](test_progress.py) | 驱动真实前端门、调度排空动作和租约到期处理。两个节点代理启动一个调度进程和两个 worker。旧进程完成第 7 步，替换进程保持空闲，检查提交和撤回后紧接着的第二次变更。 |
| [构建与扩缩容](test_waves.py)、[集体操作](test_collective.py)、[控制面](test_control_plane.py) | 穷举三个参与者分配三个构建任务的 512 种组合。破坏就绪凭证的各个字段或移除成员，验证整组重建。实际替换控制面四项服务并检查撤回顺序。 |
| [进程换代](test_incarnation.py)、[进程 RPC](test_process_rpc.py)、[快照与回收](test_storage.py) | 在进程创建和 RPC 等待点插入超时、检入和退出报告。用真实文件、BlobStore 和 SQLite 检查双读者、并发发布和 32 种保留引用组合。 |
| [单元运行时](test_unit_lifecycle.py)、[配置与资源](test_context_model.py) | 按实际取得的服务推导卸载范围，逐片中断预加载。以双键快照检查提交及撤回回调，注入关闭错误后检查已关闭资源是否构成正确顺序的前缀。 |
| [共享内存与 TCP](test_ipc_streams.py)、[重连与 RPC](test_ipc_protocol.py) | 用绝对区间队列对照 16 至 95 字节的环。子进程在读端读空后发布并退出。枚举三名生产者各两帧的 90 种交错，用真实 ZMQ 回环检查超时与取消。 |
| [内核链接](test_kernel_links.py)、[权重](test_weight_model.py)、[容量](test_holder_model.py) | 枚举四个实现的 24 种注册顺序，分别检查固定和自动选择。用真实 safetensors 验证半写撤回后的内容、地址和计数，枚举可行容量对照分配结果。 |
| [停止串](test_text_stream.py)、[平台](test_platform_model.py)、[构建](test_artifact_model.py) | 对照整串解码检查跨块、逐字节 UTF-8 的输出。对比模拟平台和 CPU 张量的地址边界，向捕获器逐点注入异常。四个并发调用者共用文件锁，编译器生成真实头文件依赖。 |

Tier 1 的五个状态机分别为 `ConfigMachine`、`QueueModel`、`Budget`、`RingMachine` 和 `Reconcile`。它们依次检查配置可见性、排队顺序、容量预算、环形缓冲区和权重布局变化。

## Tier 1 实现反例与修复

对每行选一条定向用例，在同一 Linux 环境中分别加载公开基线 `92223f6` 和修复后的 `engine/`。**35 条用例在基线全部失败，修复后全部通过。** 表中序号链接到回归函数，方括号给出本次选取的 pytest 参数，源码行号取自修复版。变体统计单独计算，部分实现问题由边界枚举或故障注入发现。

服务独占在 `engine/core/manifest/checks.py` 中对任意部署拓扑一律严格检查。[包校验](../../../deploy/pkg/verify.py) 在显式开启 `allow_multiple_models=True` 时，会按单个已安装模型拆分成独立候选 worker 角色分别调用 `check_tree`，确保核心静态检查不包含部署侧特判，且仍能捕获每个候选模型内的服务冲突与必需服务环。

| 反例 | 修复 | 位置（相对 `engine/`） | 回归 |
|---|---|---|---|
| [空闲 worker 重启后第二次变更超时](../../../doc/framework-bugs/2026-11-15-a-restarted-worker-times-out-on-pause-while-idle.md) | 首次恢复或撤回重启时继承已完成的步号，拓扑比较忽略启动步号 | [`core/change/coordinator.py:147,622–623,727,903,908`](../../../engine/core/change/coordinator.py#L147)、[`core/change/protocol.py:93–94`](../../../engine/core/change/protocol.py#L93-L94)、[`core/change/participant.py:730–731`](../../../engine/core/change/participant.py#L730-L731)、[`core/supervisor/protocol.py:43–44`](../../../engine/core/supervisor/protocol.py#L43-L44)、[`core/supervisor/supervisor.py:370–371,475–482,514–527`](../../../engine/core/supervisor/supervisor.py#L370-L371)、[`unit/runtime/host.py:245–246`](../../../engine/unit/runtime/host.py#L245-L246) | [1](test_progress.py#L193) `[False]` |
| [同一角色重复提供服务](../../../doc/framework-bugs/2026-12-26-service-collision.md) | 记录提供者，含宿主保留的服务，同角色查重 | [`core/manifest/checks.py:140–160`](../../../engine/core/manifest/checks.py#L140-L160) | [2](test_planning.py#L50) `[proc.streams@1]` |
| [必需服务相互等待](../../../doc/framework-bugs/2026-12-26-mandatory-service-cycle.md) | 按必需边检查拓扑顺序，可选边允许回退 | [`core/manifest/checks.py:145,161–176`](../../../engine/core/manifest/checks.py#L145) | [3](test_planning.py#L31) |
| [修改共享扩展却漏掉重启](../../../doc/framework-bugs/2026-12-26-native-declaration.md) | 将带 ABI 后缀的文件路径映射成导入名，统一检查、规划和运行时判定 | [`core/common/manifest.py:44–49`](../../../engine/core/common/manifest.py#L44-L49)、[`core/manifest/checks.py:260–273`](../../../engine/core/manifest/checks.py#L260-L273)、[`core/deps/planner.py:292–304`](../../../engine/core/deps/planner.py#L292-L304)、[`unit/runtime/runtime.py:736–749`](../../../engine/unit/runtime/runtime.py#L736-L749) | [4](test_planning.py#L96) `[False]` |
| [故障与内部变更交替使普通请求饥饿](../../../doc/framework-bugs/2026-12-26-fault-starves-apply.md) | 处理故障时保留已用的插队次数 | [`core/change/queue.py:58–80`](../../../engine/core/change/queue.py#L58-L80) | [5](test_progress.py#L82) `[mutant-ResetCredit]` |
| [提前到达的暂停越过排空](../../../doc/framework-bugs/2026-12-26-early-pause.md) | 必需排空完成前拒绝暂停，保留原排空回复 | [`core/change/participant.py:560–561`](../../../engine/core/change/participant.py#L560-L561) | [6](test_protocol_replay.py#L163) `[True]` |
| [旧回执推动新事务提交](../../../doc/framework-bugs/2026-12-26-stale-phase-receipt.md) | 核对排空、暂停和执行回执的类型及事务号 | [`core/change/coordinator.py:461–467`](../../../engine/core/change/coordinator.py#L461-L467) | [7](test_coordinator_contract.py#L23) `[Execute]` |
| [提交钩子失败后旧撤回解除隔离](../../../doc/framework-bugs/2026-12-26-failed-commit-abort.md) | 已隔离的事务继续拒绝撤回 | [`core/change/participant.py:750–751`](../../../engine/core/change/participant.py#L750-L751) | [8](test_trace_replay.py#L62) `[mutant-UndoCommit]` |
| [扩容时新旧成员互等](../../../doc/framework-bugs/2026-12-26-split-rank-start.md) | 把同一角色的重启和新增成员放在同一批启动 | [`core/change/coordinator.py:672–682`](../../../engine/core/change/coordinator.py#L672-L682) | [9](test_waves.py#L131) `[1-2]` |
| [旧组尚未退出就构造新组](../../../doc/framework-bugs/2026-12-26-rank-epoch-overlap.md) | 先确认所有待替换成员已停止，再启动候选 | [`core/change/coordinator.py:677–682`](../../../engine/core/change/coordinator.py#L677-L682) | [10](test_waves.py#L131) `[2-3]` |
| [缩为单成员后撤回丢失旧组约束](../../../doc/framework-bugs/2026-12-26-shrink-rollback.md) | 记录退出成员的集体通信属性，按持久化决定整组恢复 | [`core/change/coordinator.py:148,154–155,661–662`](../../../engine/core/change/coordinator.py#L148) | [11](test_waves.py#L183) `[abort-False]` |
| [旧撤回清空新事务记录](../../../doc/framework-bugs/2026-12-26-late-control-abort.md) | 核对事务号后才清除本地准备记录 | [`core/control/host.py:400–407`](../../../engine/core/control/host.py#L400-L407) | [12](test_control_plane.py#L36) `[late]` |
| [启动超时覆盖已检入状态](../../../doc/framework-bugs/2026-12-26-spawn-timeout-race.md) | 仅等待启动的记录转为失联，保留同代检入与退出证据 | [`core/supervisor/supervisor.py:405–415`](../../../engine/core/supervisor/supervisor.py#L405-L415) | [13](test_process_rpc.py#L29) `[mutant-ClobberCheckIn]` |
| [向失联主机发起启动](../../../doc/framework-bugs/2026-12-26-spawn-lost-host.md) | 重新注册前拒绝启动 | [`core/supervisor/supervisor.py:397–402`](../../../engine/core/supervisor/supervisor.py#L397-L402) | [14](test_process_rpc.py#L29) `[mutant-LostHost]` |
| [停止超时丢失退出证据或永久等待](../../../doc/framework-bugs/2026-12-26-stop-timeout-race.md) | 承认同代退出报告和心跳，缺少证据时标记失联并唤醒等待者 | [`core/supervisor/supervisor.py:206–211,441–447`](../../../engine/core/supervisor/supervisor.py#L441-L447) | [15](test_process_rpc.py#L118) `[heartbeat]` |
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
- 数据面假定每条流内有序，允许不同 rank 和不同流交错。队列深度、草稿宽度、页和槽的数量受各模型限制。接受长度模型假定每次成功验证至少前进一步。HTTP 模型把字段读取和状态发布分成独立动作，发送进展依赖重试后能够写入或到期。
- CPU 测试通过可控事件、录图器和通信替身注入故障，验证调度、缓冲区内容和主机侧交接。热入口的 AST 检查只覆盖列出的直接调用。设备内存序、通信库会合、算子数值和端到端延迟仍需独立硬件实验。
