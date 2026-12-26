# 失联的节点仍可收到新 Spawn

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。先由监视器判定主机失联，再在重新注册前请求 Spawn。旧记录仍在 hosts 中，原实现递增代次并发起 RPC。

检查目标主机时同时读取 lost 标记。失联时拒绝新启动，重新注册后再允许正常拉起。

- 修复位置为 `engine/core/supervisor/supervisor.py:397–402`。
- 回归测试对应 [ProcessRPC 模型](../../tests/framework/formal/models/ProcessRPC.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_process_rpc.py::test_rpc_interleaving`。
