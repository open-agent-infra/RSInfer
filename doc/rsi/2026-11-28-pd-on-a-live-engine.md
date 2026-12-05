# Prefill/Decode 分离在跑着的引擎上的验证（2026-11-28，RTX 4090 D）

记录人：Claude Opus 5.5（Cursor）。对应分支 `feat/pd-disaggregation`，设计见 [../specs/2026-11-27-pd-disaggregation.md](../specs/2026-11-27-pd-disaggregation.md)。

（2026-11-30 注：这份记录做的时候，`mooncake` 后端还是 prefill 端写；之后改成了 decode 端单边读，见设计文档 §11。改完以后 `tests/gpu/test_pd_mooncake.py` 在这台机器上重跑过，三组都通过。这台机器验不了 RDMA：两块 InfiniBand 网卡的端口是 DOWN；RoCE 的 `mlx5_bond_0` 在容器里没有配 GID，建不了连接；GeForce RTX 4090 D 也不支持 GPUDirect RDMA，注册显存会报 `Bad address`。另外，没有可用的 HCA 时，Transfer Engine 会静默退回 TCP，要看 worker 日志里有没有 `Using RDMA transport` 才知道实际走的是什么。）

功能是在 CPU 上写完、测完的（`tests/units/pd/`、`tests/scenarios/test_pd.py`）。这份记录是之后在 GPU 上做的三件事：

- 用两个跑着的引擎加路由验证真 Mooncake Transfer Engine；
- 分别热改 decode 引擎和 prefill 引擎；
- 断开 prefill 引擎看回退。

## 结论

1. **输出和单引擎逐字相同。** 9 个请求（8 个不同 prompt，外加一个重发）经路由得到的文本，和同一份权重、同样参数、不分离的单引擎完全相同。每个 prompt 521 token，交接点在 512。
2. **检查点确实是传过来的，不是 decode 引擎自己算的。** decode 侧三代账本卸载时打印的计数合计：收到 8 次、失败 0 次、回退 1 次（那次是故意停掉了 prefill）。prefill 侧合计发送 8 次。热改后的那代账本还用 probe 逐个打印了到达的检查点（512 token）。
3. **热改不断 PD。** 下表里各步之后，传输都照常进行：

   | 热改了什么 | 结果 |
   |---|---|
   | decode 侧只重载 `executors.pytorch` | `state.host_cache`、`core.state.alloc`、`core.state.weights` 仍是第 1 代；执行器重新挂接 store，向 TE 注销又重新注册显存，Transfer Engine 没有重新 `initialize` |
   | decode 侧重载 `core.state.alloc`（带 probe） | 新账本在同一端口重新绑定 bootstrap，重新问到 endpoint |
   | prefill 侧同时重载 `executors.pytorch`、`core.state.alloc`、`policies.fcfs` | 同上 |
   | 撤掉 probe（`apply --source` 仓库本身） | decode 引擎的身份回到最初的 `3ef799de6a07cb62` |

4. **断开 prefill 后会回退。** 停掉 prefill 引擎后发一个请求：路由记下连不上 prefill；decode 引擎等满 `pd.timeout_s`（30 秒）后打印 `no checkpoint in 30.0 s; the request computes its prompt`，自己算 prompt，输出仍和单引擎相同。之后冷启动一个新的 prefill 引擎，decode 引擎不用重启就能继续收检查点。
5. **为改代码重启引擎 0 次。** 停 prefill 是故意测回退。

## 过程

模型：`tests/gpu/test_pd_mooncake.py` 用的小随机 Qwen3.8（`tiny_config`，词表 300 的词级分词器），f32。两个引擎加一个基线引擎都放得进 24 GB（`--mem-fraction 0.2`）。参数：`--page-size 4 --max-context 1024 --token-budget 256`，即 chunked prefill，交接点 512 落在第 2 个 chunk 中间；`--disaggregation-transfer-backend mooncake`，TE 走 TCP（`MC_FORCE_TCP=1`，日志里是 `TcpTransport`）。

| 做了什么 | 结果 |
|---|---|
| 单引擎跑 prompt 0–7，停 | 基线 |
| 起 prefill、decode、`pd_router.py` | `/health` 两边 200 |
| prompt 0、1 | 与基线相同 |
| decode：工作区里 `executors/pytorch/unit.py` 末尾加 `# PROBE`；`check`、`apply --dry-run`（计划：worker 只重载 `executors.pytorch`，前端和 `core.sched` 排空）、`apply` | 提交 |
| prompt 2 | 与基线相同 |
| decode：工作区里 `DisaggLedger._expected` 加一行 probe，`apply`（计划：sched 重载 `core.state.alloc`） | 提交；旧账本卸载时打印 `paired 3, received 3, failed 0` |
| prompt 3 | 与基线相同；`PROBE room …: 512 tokens arrived` |
| prefill：同一个工作区再加 `policies/fcfs/unit.py` 的 `# PROBE`，`apply`（计划：sched 重载 `core.state.alloc`、`policies.fcfs`，worker 重载 `executors.pytorch`） | 提交；旧账本 `paired 4, sent 4` |
| prompt 4、5 | 与基线相同；两条新的 PROBE |
| 停 prefill；prompt 6 | 30 秒后与基线相同；`gave_up 1` |
| 冷启动 prefill；decode `apply --source` 仓库本身（撤 probe） | 身份回到 `3ef799de6a07cb62` |
| prompt 7、0 | 与基线相同 |
| 停两个引擎和路由 | decode 最后一代 `paired 2, received 2`，prefill `paired 2, sent 2`；显存、tmux 都清干净 |

## 同一台机器上的 GPU 测试

`tests/gpu/test_pd_mooncake.py` 三组参数都通过（207 秒）：

- CUDA + mooncake：prefill `sent 2`，decode `received 2`；
- CUDA + stream；
- CPU + mooncake。

## 另一组：真分词器，stream 后端

同一时段另一个会话（同一任务的另一路，见下面「环境上的事」）在同一张卡上做了一组互补的验证，补上了真分词器、长一些的 prompt 和 `stream` 后端。

模型：按 Qwen3.8-27B 的 config 改小的 8 层随机权重（hidden 512，GDN 和 full attention 3 比 1，真分词器，词表 248320），f32，1.04 GiB；`--mem-fraction 0.25 --max-context 4096 --token-budget 2048`，传输后端 `stream`。四个 prompt 共用约 620 token 的系统提示（共 651–656 token，交接点 640），各生成 24 个 token，temperature 0。

| 做了什么 | 结果 |
|---|---|
| 单引擎跑 4 个 prompt，停 | 基线，四条输出互不相同 |
| 起 prefill、decode、`pd_router.py`；4 个 prompt | 与基线逐字相同 |
| decode：工作区里 `policies/fcfs/unit.py`、`executors/pytorch/unit.py` 加 `# PROBE`，`apply --dry-run`（计划只重载这两个单元，`state.host_cache`、`core.state.alloc` 不在里面）、`apply` | 提交；换个顺序再发 4 个 prompt，与基线相同 |
| 两边：工作区里 `disagg.py` 加 probe（心跳、每次配对、worker 的每个答复），`apply`（重载 `core.state.alloc`） | 提交；旧账本卸载时：decode `paired 9, received 8, local 1`，prefill `paired 9, sent 8, gave_up 1`。重发的那个 prompt 在 decode 自己的缓存里已有，不用传；prefill 为它锁着的检查点 30 秒后放掉 |
| 停两个引擎和路由 | 最后一代：prefill `sent 11`，decode `received 11`，失败 0、回退 0。其中 3 个是这一路发的；另外 8 个是另一路误发到这个路由上的（也都传成功了，但没有对照基线） |

另外用 Transfer Engine 单独试了两个进程的显存之间经 TCP 写 4 MiB（`MC_FORCE_TCP=1`），内容正确。

## 环境上的事

- 这一段有两个 agent 会话同时在做同一个任务，共用 `/dev/shm/rsi` 和这张卡，也共用本地工作区（最后由其中一路审过、合到一个 commit 里）。一路的 PD 引擎占着端口 8100–8102（运行目录 `run/base`、`run/pre`、`run/dec`）；另一路第一次起基线时用了 8100，前端绑不上而失败，8 个请求就发到了前一路的路由上，那组结果作废。之后的端口都在运行时随机挑空闲的，运行目录也分开。
- 起 decode 引擎时显存一度不够（另一路的两个 worker 各占约 7 GB），等那边的进程退出后再起就正常了。
