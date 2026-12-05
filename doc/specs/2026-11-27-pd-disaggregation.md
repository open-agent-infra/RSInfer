# Prefill/Decode 分离（2026-11-27）

- 日期：2026-11-27（11-28 定稿）。
- 状态：已实现，分支 `feat/pd-disaggregation`，叠在 `feat/hicache-mooncake`（分层前缀缓存）之上：两者共用 worker 上的 `state.host_cache` 单元和调度器到 worker 的控制流。
- 参照：SGLang 的 `disaggregation/`（router 分配 `bootstrap_room`、decode 侧预分配页、prefill 侧 `KVSender` 写进去、`mini_lb`）。
- 范围：每个引擎一个调度域，域内任意多个 rank（两边 rank 数相同，rank r 和 rank r 交接）；Qwen3.8（GDN 槽）的路径测过，DS1017（SWA 槽）走同一套代码但没测。传输后端 `mooncake`（D 用 Mooncake Transfer Engine 单边读 P 的显存，RDMA 或 TCP）和 `stream`（ZMQ + 主机暂存，CPU 也能跑）。

## 1. 要做的事

一个请求的 prompt 由 prefill 引擎（P）算，decode 引擎（D）接着生成。P 和 D 是两个完整的引擎，各有前端、调度宿主和 worker，可以在不同机器上。

做法和 SGLang 一样：router 把同一个请求发给两边，带同一个 `bootstrap_room`；D 先在自己那里留好放 KV 的位置，告诉 P；P 算完把检查点交过去（`mooncake`：D 从 P 的显存里单边读，审查 #2 时提的方向；`stream`：P 经主机内存发过去）；D 拿到以后接着算。不同的地方是"交接的是什么"：RSInfer 的前缀缓存（`RadixLedger`）以**检查点**为单位，即到某个网格位置为止的 KV 页加上那个位置的槽状态（GDN 的 conv/temporal state，或 DS1017 的窗口）。PD 交接的就是一个检查点，D 收到以后把它嫁接进自己的 radix 树（`graft`，和分层缓存恢复用的是同一个入口）。之后这个请求在 D 上就是一次普通的前缀命中：从检查点往后算完剩下的 prompt，自己采样，然后 decode。

## 2. 流程

```
客户端 ──▶ deploy/pd_router.py ──┬─▶ P：前端 ─▶ 调度宿主（DisaggLedger, prefill）─▶ worker（PdTransport）──┐
                                 └─▶ D：前端 ─▶ 调度宿主（DisaggLedger, decode） ─▶ worker（PdTransport）◀─┘
                                                    │   ▲                                         KV 页 + 槽
                                                    └───┘ bootstrap 套接字：Destination / Status
```

1. **router**（`deploy/pd_router.py`）：每个请求随机取一个 63 位的 `bootstrap_room`，同时发给 P（`max_tokens=1`，不流式）和 D（按客户端要的，流式或不流式），两份都带 P 的 bootstrap 地址（`bootstrap_host`、`bootstrap_port`）。客户端只拿到 D 的回答；P 的回答读掉丢弃。
2. **前端**（`frontend.http`）：三个 `bootstrap_*` 字段必须同时有或同时没有，有就写进 `NewRequest.disagg`（`Disagg(room, "host:port")`）。
3. **调度宿主收请求**（`core.sched` 的 `_take_requests`）：`disagg` 不为空就调 `ledger.pair(request, room, bootstrap, prompt)`。不是 PD 引擎的账本返回 `NOT_PAIRED`，请求直接以错误结束，不会被当成普通请求偷偷算掉。
4. **D 等检查点**（`DisaggLedger.defer`）：先算交接长度 `L`（§3）。D 自己的缓存已经有到 `L` 的检查点，就不用传，直接按普通请求处理。否则：
   - 从 radix 账本租一段（`lease`）：锁住已命中的节点，取到 `L` 为止还缺的页和一个槽；
   - 给本引擎的每个 worker 发 `pd_expect`（这些 item，以及告诉了 P 的 endpoint 列表）；
   - 往 P 的 bootstrap 套接字推一条 `Destination`：room、D 的回告地址、D 各个 rank 的 endpoint、这些 item、`kv_offset`、`L`。
   - 请求在这期间一直是 deferred，不占行，也不准入。
5. **P 算检查点**（`DisaggLedger.admit` / `commit` / `release` / `retire`）：
   - 准入时如果 P 自己的缓存已经有到 `L` 的检查点，就直接锁住它；否则用 `RadixLedger.mark(request, L)` 让这个请求在 `L` 处留状态（复用分叉点的机制：包含 `L` 的那个 chunk 在 `L` 处 track）。
   - 检查点进树以后（请求提交一个 chunk 时，或请求结束时；开 overlap 时可能要等在途的步退休）把节点租住。谁算出来的都行，别的请求先插进去的也算。
   - 检查点和 `Destination` 都到了，给本引擎的 worker 发 `pd_send`：源 item、D 的 item、D 的 endpoint 列表。
6. **worker 之间传**（`state.host_cache` 的 `PdTransport`，§5）。
7. **D 接上**：D 的 worker 等检查点写进 item 以后才回答 `pd_expect`。D 的调度宿主随后 `graft`，请求下一轮 `defer` 不再拦，准入时前缀就是 `L`，接着算 `[L, N)` 并采样。
8. **P 放锁**：worker 回答了 `pd_send`（stream 已经发出去；mooncake 是 D 读完说了 `done`、说了 `refuse`，或者等满 `pd.abort_timeout_s`）就解除租约。P 的请求本身早在出 1 个 token 时就结束了，锁比请求活得久。

### 2.1 和 SGLang 的差别

- SGLang 的 D 直接用 P 采样出来的第一个 token。这里 D 从 `L` 起至少还要重算 `alloc.prefix_replay_tokens`（默认 1）个 token，并自己采样第一个 token。P 那 1 个 token 由 router 丢掉。好处是 D 的输出和单引擎完全一样，不依赖 P 的采样，也不用传 logits；代价是 D 多算 `N - L` 个 token（最多一个网格，GDN 是 64）。
- SGLang 传的是全部 prompt 的 KV。这里传的是到 `L` 的检查点，因为 radix 树只在网格上保存槽状态。
- bootstrap 在调度宿主之间（ZMQ PUSH/PULL），数据在 worker 之间。和 SGLang 一样，调度器碰不到 KV 字节。

## 3. 交接长度

`L = len(radix._limit(prompt)) // grid * grid`：`_limit` 先留出 `alloc.prefix_replay_tokens` 个 token 不算，剩下的部分再往下取整到检查点网格（GDN：`lcm(64, page)`；SWA：页）。两边用同一个函数算，`Destination` 里带着 D 的 `L`，P 发现两边不一致（页大小或网格不同）就让这一对失败。`L = 0`（prompt 短于一个网格）时两边各算各的，不传。

## 4. 失败、超时和回收

原则：**D 只有在自己的 worker 答复以后，才把租来的 item 还回去，从不只因为超时就还**。分层缓存的恢复也守同样的约定。超时只决定"请求不再等、自己算"，不决定"item 可以给别人"。

| 情况 | 结果 |
|---|---|
| P 没收到请求 / P 挂了 / bootstrap 消息丢了 | D 等 `pd.timeout_s` 后发 `pd_cancel`，请求自己算 prompt。D 的 worker 回答 expect（`cancelled`）以后，D 才放回 item |
| P 的请求在检查点之前结束（被取消、出错） | P 给 D 推 `Status`；D 马上 cancel，请求自己算 |
| `Destination` 比 P 的请求先到 | P 按 room 暂存，最多 `pd.timeout_s`；请求来了再配上。过期就给 D 推 `Status` |
| P 的请求已经结束，`Destination` 才到 | P 记得最近失败的 room（`pd.timeout_s`），立刻回 `Status` |
| P 锁住了检查点，但 `Destination` 一直不来（D 已经自己算了） | P 等 `pd.timeout_s` 后放锁 |
| `L`、rank 数或 item 数对不上 | P 给 D 推 `Status`，D 自己算 |
| 传输失败（P 的 worker 回答失败） | P 给 D 推 `Status`；D 的 worker 回答失败 |
| D 已 cancel，但数据已经到了 | 数据有效，照样 `graft` 进树，留给以后的请求用 |
| D 的 endpoint 过时（状态单元重载、显存地址变了） | D 的 worker 拒绝 `pd_expect`（命令里带着告诉 P 的 endpoint，和自己当前的不同），也不放行任何写入；D 的调度宿主重新问 endpoint |

worker 侧（`pd.py`）：

- **stream**：
  - D 收到数据，先在 I/O 线程上拷进自己的主机缓冲（`stage`），再 H2D 拷进 item（`copy`），拷完才回答 expect；
  - `stage` 期间来了 cancel，数据丢掉，item 一个字节也没写，直接回答 expect（`cancelled`）；`copy` 期间来了 cancel，要等拷完（item 正被写着，不能还）；
  - 已经回答过的 room 再来数据就丢掉。
- **mooncake**：
  - P 发 `offer`：自己的 Transfer Engine session、每个 segment 的基址、源 item。P 的调度宿主一直租着这些页和槽，直到 D 说 `done`/`refuse`，或者 `pd.abort_timeout_s` 到了；
  - D 收到 offer，只有 expect 还在等、没被 cancel、权重和尺寸都对、而且离取下这条消息不到 `pd.abort_timeout_s` 的四分之一，才在 I/O 线程上单边读进自己的 item；否则回 `refuse`；
  - 读完了才回答 expect，并告诉 P `done`。读结束时已经超过取下消息后 `pd.abort_timeout_s` 的一半，就不用这次读的结果（回答失败，`done(ok=False)`）：P 放锁最早在发出后 `pd.abort_timeout_s`，所以 D 用的数据一定是 P 还锁着时读的；
  - 读的过程中来了 cancel，等读完：读成功就照样回答成功（数据有效，调度宿主照样嫁接）；
  - 谁都不写对方的内存：P 的显存只被读，D 的 item 只被 D 自己写。原来 P 端写的做法，D 放手以后迟到的写会写坏已经分给别的请求的 item；改成读以后，最坏只是 D 丢掉这次读。
- **先到的消息**：D 的调度宿主同时告诉自己的 worker（`pd_expect`）和 P（`Destination`），所以 P 的数据或 `offer` 可能比 `pd_expect` 先到 D 的 worker。这些消息按 room 暂存 `pd.abort_timeout_s`，`pd_expect` 一到马上处理。

不阻塞：

- 两侧的 bootstrap 套接字和 worker 的传输套接字都只做非阻塞收发（`NOBLOCK`）。发不出去的消息丢掉并打日志，由对面的超时兜底，调度循环和 worker 循环不会被对端卡住。
- Transfer Engine 的同步读在 D 的 worker 的一个 I/O 线程上。
- 一个 pair 的处理出了异常，只让这个 pair 失败（回答 `ok=False`，item 还有人在写时等写完）；其他 pair 照常。

drain（热改前的排空，`cache_pending`）只等 worker 正在做的传输，即没回答的 `pd_expect` / `pd_send`。P 锁着、只等 `Destination` 的检查点不算在内；如果这次改动重建了账本，D 会超时，然后自己算。

## 5. 传输后端（`state.host_cache` 的 `pd.py`）

- **endpoint**：D 的每个 worker 回答 `pd_endpoint`，内容是一个 JSON，调度器不解析：
  - 地址、后端、两种布局的指纹（`Layout.fingerprint`）、权重版本（`weights.version`）。
  D 的调度宿主把各 rank 的 endpoint 按 rank 排成列表，放进 `Destination`；P 的 rank r 只取第 r 个。布局指纹对不上（模型、dtype、页大小不同）或权重版本不同（另一份 checkpoint，或一边换过权重）时，P 的 worker 直接拒绝；D 收到的 `offer`/数据头里也带着 P 的权重版本，对不上就不收（P 检查过以后 D 才换的权重）。D 换了权重，endpoint 也就变了，`pd_expect` 会因为 endpoint 过时被拒，D 的调度宿主重新问。
- **stream**（2026-11-28 改过，原来的写法在 worker 循环线程上分配 pinned 内存、两边各多拷三次）：
  - 一个检查点放在一块主机缓冲里（GPU 上是 pinned），每个 segment 在一个两边都能从布局算出来的对齐偏移上；
  - P：I/O 线程分配缓冲；worker 循环用分层缓存的拷贝流把源 item D2H 进去；拷完把整块作为一帧零拷贝发出（`copy=False`，带 tracker，ZMQ 用完前缓冲一直留着）；
  - D：零拷贝收（`copy=False`）；I/O 线程把这一帧拷进自己的 pinned 缓冲（这是主机上唯一的一次拷贝，`ctypes.memmove`，不占 GIL）；worker 循环再把它 H2D 拷进 item；
  - 所以 worker 循环线程上只有排队拷贝、收发和查看完成，和检查点大小成正比的活都在 I/O 线程上，其他请求的步不受影响；
  - 每个对端最多排 16 条消息（`SNDHWM`）：对端没了的时候，最多 16 个检查点的缓冲被 ZMQ 留着，再发就失败，D 侧照常回退。
- **mooncake**（2026-11-30 从 P 端写改成 D 端单边读）：两侧 worker 在 attach 时把状态存储的显存注册给 TE（`batch_register_memory`），detach 时（等 I/O 线程上的读结束后）注销。D 收到 `offer` 后，在 I/O 线程上调 `batch_transfer_sync_read(P 的 session, 本地地址, P 的地址, 长度)`，把每个 segment 里"两边都连续"的行段合成一次读（item `i` 在第 `i + 1` 行，第 0 行是 padding）。协议和网卡用 PD 自己的 `pd.transfer_protocol` / `pd.ib_device`（`--disaggregation-ib-device`，同 SGLang）；`tcp` 时设 `MC_FORCE_TCP=1`，否则 TE 会自己挑 RDMA 网卡。没装 `mooncake` 时 attach 报清楚的错（`importlib` 加载，CPU CI 的 pyright 不需要它）。

## 6. 和分层缓存的关系

- 调度宿主：`DisaggLedger` 包在 `RadixLedger` 或 `HierarchicalLedger` 外面，两者共用同一个 `CacheClient`。`DisaggLedger.poll` 统一拉一次答复，自己的调用自己处理，其余交给 `HierarchicalLedger.poll(done=...)`。
- worker：`pd.mode` 非空时，即使 `hicache.capacity_bytes = 0` 也起 `HostCacheService`，只是不分配 L2 池。
- 两者同时开时：
  - P 的检查点照常备份到 L2/L3；
  - D 嫁接进来的检查点不备份（和 L2 恢复回来的一样）；
  - D 自己 L2 里有更长的前缀时，仍然先等 P。

## 7. 配置和启动

| 键 | 归属 | 含义 |
|---|---|---|
| `pd.mode` | `state.host_cache`（`core.state.alloc` 读） | `""` / `prefill` / `decode` |
| `pd.transfer_backend` | `state.host_cache` | `mooncake` / `stream` |
| `pd.transfer_protocol` / `pd.ib_device` | `state.host_cache` | mooncake 的协议（`tcp` / `rdma`）和 RDMA 网卡 |
| `pd.transfer_port` / `_bind` / `_host` | `state.host_cache` | worker 监听 `port + rank`；`host` 是对端连回来用的地址，空则 `POD_IP`、`HOST_IP`、本机名 |
| `pd.abort_timeout_s` | `state.host_cache` | 见 §4 |
| `pd.bootstrap_port` / `_bind` / `_host` | `core.state.alloc` | 调度宿主的 bootstrap 套接字 |
| `pd.timeout_s` | `core.state.alloc` | 见 §4 |

`pd.mode` 由 worker 侧单元拥有，原因和 `hicache.capacity_bytes` 一样：调度宿主的单元读得到 worker 单元的键，反过来测试床里读不到。约束：`pd.mode` 非空时必须 `alloc.radix_cache = true`、`sched.domains = 1`。

`deploy/rsinfer.py serve` 的参数沿用 SGLang 的名字：`--disaggregation-mode`、`--disaggregation-bootstrap-port`（默认 8998）、`--disaggregation-bootstrap-host`、`--disaggregation-transfer-backend`（CUDA 上默认 `mooncake`，CPU 上默认 `stream`）、`--disaggregation-ib-device`（给了就用 RDMA）、`--disaggregation-transfer-port`（默认 9100）、`--disaggregation-transfer-host`、`--disaggregation-timeout`。没有 `--disaggregation-mode` 却给了其他 `--disaggregation-*`、和 `--disable-radix-cache` 一起用、`--disaggregation-ib-device` 配 `stream`，都直接报错，不静默忽略。起法见 `deploy/pd_router.py` 的 docstring。

## 8. 接口改动（`engine/core/contracts/`）

- `requests.py`：新增 `Disagg`，`NewRequest.disagg: Disagg | None = None`。
- `ledger.py`：`Ledger.pair(request, room, bootstrap, prompt) -> str`。
- `cache.py`：
  - 操作 `pd_endpoint` / `pd_expect` / `pd_send` / `pd_cancel`；
  - `Command.room` / `endpoint` / `dst_items`；
  - `Reply.endpoint`。

在途消息的兼容性：新增字段都有默认值，旧消息照常解码；msgspec 忽略不认识的字段，新消息到了旧的接收方也能解码。`pd_*` 命令只在 `pd.mode`（startup 绑定）打开时才会发。

## 9. 限制

- 每个引擎一个调度域：请求落在哪个域，要到准入时才定，而 `pair` 发生在收到请求时。
- 两边 rank 数必须相同，rank r 和 rank r 交接；不支持 P/D 用不同 TP。
- D 上前缀相同、同时等待的几个请求各传一份（第二份 `graft` 时发现树里已有，item 还回去）。SGLang 也是每个请求各传各的。
- mooncake 只在 TCP 上验过（4090 机器，`MC_FORCE_TCP=1`），RDMA 没验：这台机器的 InfiniBand 端口是 DOWN，RoCE 网卡在容器里没有 GID，GeForce 卡也不支持 GPUDirect RDMA。没有可用的 HCA 时，Transfer Engine 会静默退回 TCP，要看 worker 日志里的 `Using RDMA transport` 才能确认。
- DS1017（SWA 槽）没有测过 PD。

## 10. 测试

- `tests/units/pd/test_disagg.py`：调度侧状态机，真 radix 账本加真 ZMQ 套接字。覆盖：
  - 等待、嫁接、超时 cancel、`Status`、cancel 之后才到的数据；
  - endpoint 过时、先到的 `Destination`；
  - overlap 下延迟结束、锁超时、不匹配的目的地、发送失败；
  - 每个用例结束时都检查没有留下任何租约或 item。
- `tests/units/pd/test_transport.py`：worker 侧，stream 和 mooncake 两种（mooncake 用 `fake_transfer_engine.py`，进程内按地址 memmove，越界即失败）。覆盖：
  - 逐字节一致；
  - 数据先于 expect 到达；
  - cancel 之后不再写；
  - 读的过程中来了 cancel，等读完并保留读到的；读结束得太晚不用；offer 取下太久才轮到就不读并回 `refuse`；没人读的 offer 到时放手；
  - 权重不同（P 那边或 D 那边换过权重）都不交接；一个 pair 出异常，其他 pair 照常；
  - endpoint 过时、布局不同；
  - stream：主机缓冲迟迟分配不出来时两边的 worker 循环照常转（每轮都很快返回），`stage` 期间 cancel 不写 item。
- `tests/units/pd/test_stack.py`：同一个进程里两套真调度器加真 worker（P 和 D），D 的输出和 HF 逐 token 相同。组合有 stream、stream + overlap、mooncake（假 TE）、stream + 分层缓存；另有：
  - 没有 P 时 D 超时后自己算，结果仍和 HF 相同；
  - 没有 D 时 P 到时放锁；
  - 非 PD 引擎拒绝带 room 的请求。
- `tests/scenarios/test_pd.py`：真进程。两个 `serve` 起的 CPU 引擎加 `pd_router.py`，经 HTTP 的文本（含流式）和 HF 相同；从 D 调度宿主日志里的计数确认 D 收到了 P 的检查点，没有失败也没有超时。
- `tests/gpu/test_pd_mooncake.py`（手动）：真 Mooncake Transfer Engine，GPU 和 CPU 都跑。经 router 的输出和不分离的单引擎相同。
- `tests/units/pd/test_flags.py`：`--disaggregation-*` 参数（缺 mode 报错、后端默认值、RDMA 网卡）。

## 11. 2026-11-30：按 PR #2、#5 的审查意见调整

分层缓存（open-agent-infra/RSInfer#5）审了两轮才合入。下面几条是审查人在意的地方，这次对照着检查并调整了 PD：

| 审查人在意的 | PD 原来 | 现在 |
|---|---|---|
| PD 的数据面用 Transfer Engine 单边 RDMA **读**，D 直接读 P 的显存（#2 的审查意见） | P 端写（`batch_transfer_sync_write`，`begin`/`go`/`done` 握手） | D 端读（`offer` → 读 → `done`/`refuse`，§4、§5）。谁都不写对方的内存，迟到的读最坏只是被 D 丢掉 |
| 换权重时不能把旧权重的数据交给新权重用（#5 第一轮第 3 条） | 只比布局指纹 | endpoint、`offer`、数据头都带权重版本，两边都比 |
| 热路径不阻塞，CUDA 流语义正确（#5 第一轮第 1、5 条） | 已在 11-28 改过 stream；拷贝流在 #5 修正 | 读在 I/O 线程上；拷贝流先等计算流（继承 #5 的修正） |
| 一个请求的失败不能拖垮 worker 循环（#2 第 1 条、#5 加固第 1 条） | `poll` 里的异常会传到 worker 循环 | 每条消息、每个 pair 单独兜住：失败的 pair 回答 `ok=False`（item 还有人在写时等写完），其他照常 |
| CPU CI 里没有可选依赖时 pyright 也要过（#5 第一轮第 2 条） | `from mooncake.engine import ...` | `importlib` 加载；没装时 attach 给出清楚的错误 |
| `defer()` 只在能接纳时问，多调度域不泄漏状态（#5 第一轮第 4 条） | — | `DisaggLedger.defer` 走同一个调度循环，继承 #5 的修正 |
| 参数给错要报错，不能静默不生效（#5 加固第 5 条） | `--disaggregation-*` 不带 mode 时被忽略；PD 借用 `hicache.mooncake_protocol/device` | 报错；PD 有自己的 `pd.transfer_protocol` / `pd.ib_device`（`--disaggregation-ib-device`），后端在 CUDA 上默认 `mooncake` |
