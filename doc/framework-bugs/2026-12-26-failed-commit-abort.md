# 提交钩子失败后旧 Abort 能解除隔离

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。Prepare、Pause、Execute 成功，Commit 钩子抛错，随后投递同一事务的 Abort。原实现回滚并恢复服务，和已经持久化的提交决定冲突。

Abort 只拒绝 committed。提交钩子失败后的 fenced 同样保留决定，拒绝撤回并保持暂停。

- 修复位置为 `engine/core/change/participant.py:741–754`。
- 回归测试对应 [Participant 模型](../../tests/framework/formal/models/Participant.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_trace_replay.py::test_model_trace_against_real_participant`。
