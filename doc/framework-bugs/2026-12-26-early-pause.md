# 提前到达的 Pause 能越过必需的排空

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。带 `wait` 排空动作的参与者仍有一个请求。在 Drain 之前或 Drain 等待期间直接投递 Pause，原处理器会返回 Paused。

参与者只检查 Prepare。需要排空时，在 `prepared` 和 `draining` 拒绝提前暂停，保留在途排空的回复。

- 修复位置为 `engine/core/change/participant.py:550–562`。
- 回归测试对应 [DrainGate 模型](../../tests/framework/formal/models/DrainGate.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_protocol_replay.py::test_pause_cannot_bypass_a_required_drain`。
