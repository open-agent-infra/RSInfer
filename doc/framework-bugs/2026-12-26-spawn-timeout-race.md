# 迟到的 Spawn 超时覆盖已确认的进程状态

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。挂起 Spawn 回复，先送达同代 CheckIn，再让客户端超时。原实现把已运行进程改为 LOST。若其间已停止，也会覆盖退出证据。

只允许尚在 SPAWNING 的记录因 RPC 失败转成 LOST。已有同代 CheckIn 的实例继续执行现有单元健康检查。

- 修复位置为 `engine/core/supervisor/supervisor.py:405–415`。
- 回归测试对应 [ProcessRPC 模型](../../tests/framework/formal/models/ProcessRPC.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_process_rpc.py::test_rpc_interleaving`。
