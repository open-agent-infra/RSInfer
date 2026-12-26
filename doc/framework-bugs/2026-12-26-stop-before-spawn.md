# Stop 比新一代 Spawn 先到时误报进程已经停止

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。代理仅见过代次 1，先收到 Stop(2)，后收到 Spawn(2)。旧代码返回 `agent.stale_stop`，管家把尚未见过的代次当成已经结束。

把比已知记录更大的代次归到 `agent.unknown_proc`。只有确实更旧的 Stop 才能依据后继代次确认退出。

- 修复位置为 `engine/core/nodeagent/agent.py:365–371`。
- 回归测试对应 [ProcessRPC 模型](../../tests/framework/formal/models/ProcessRPC.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_process_rpc.py::test_rpc_interleaving`。
