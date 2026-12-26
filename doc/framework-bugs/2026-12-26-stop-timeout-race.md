# Stop 超时可能永久停在 STOPPING 或丢失退出证据

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。发出 Stop，丢掉回复。无报告时原记录会停在 STOPPING。同代 Exited 或 exited 心跳已到时，原调用仍可能报停止失败。

将同代退出心跳作为停止证据。RPC 失败时已有退出码则确认结束，仍未知则标为 LOST 并唤醒等待者，保留失败结果。

- 修复位置为 `engine/core/supervisor/supervisor.py:206–211,436–447`。
- 回归测试对应 [ProcessRPC 模型](../../tests/framework/formal/models/ProcessRPC.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_process_rpc.py::test_stop_confirmation_survives_rpc_timeout`。
