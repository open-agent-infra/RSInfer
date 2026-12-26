# 控制面旧 Abort 清掉新事务的本地准备记录

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。控制面准备事务 2，调用 `abort(1)` 后再执行 2。原本地参与者丢失事务 2 的反向计划和资源事务入口。

原实现先清记录再核对编号。将清空移到编号核对通过后，保留四个服务的正常撤回顺序。

- 修复位置为 `engine/core/control/host.py:400–410`。
- 回归测试对应 [Control 模型](../../tests/framework/formal/models/Control.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_control_plane.py::test_self_reload_is_part_of_the_decision`。
