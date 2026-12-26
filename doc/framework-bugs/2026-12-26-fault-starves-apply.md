# 故障变更重置内部变更的插队次数，普通 apply 饥饿

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。一个 apply 等待，先运行一次内部变更，再不断交替加入并处理故障与内部变更。每次都有非故障处理机会，apply 仍一直等。

故障出队清零了内部变更连续计数。保留已经用掉的插队机会，故障仍最优先，下一次普通出队才重新允许插队。

- 修复位置为 `engine/core/change/queue.py:58–80`。
- 回归测试对应 [Admission 模型](../../tests/framework/formal/models/Admission.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_progress.py::test_dispatch_trace`。
