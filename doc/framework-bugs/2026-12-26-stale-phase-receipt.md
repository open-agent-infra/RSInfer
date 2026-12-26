# 过期回执能推动当前事务跨过屏障

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。在协调者 RPC 边界丢掉事务 1 的 Execute，换回 `Executed(0)`。原协调者持久化了 commit。类似地，旧 Drained 和 Paused 可以推动下一阶段。

三个阶段只使用 RPC 成功状态。按请求核对相应回执类型和 change_id，失败交给既有撤回路径。该用例是消息注入。

- 修复位置为 `engine/core/change/coordinator.py:459–467`。
- 回归测试对应 [SequentialTransactions 模型](../../tests/framework/formal/models/SequentialTransactions.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_coordinator_contract.py::test_stale_receipt_is_not_a_vote`。
