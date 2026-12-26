# 缩到单 rank 后撤回丢失了旧组的恢复约束

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。把两 rank 的 collective 缩到一 rank，Execute 成功后注入故障。候选计划已无 collective 标记，原路径逐个复原旧 rank。

协调者曾只看新计划。停止被移除的成员时保留旧组属性，撤回按持久化旧拓扑重建，全部核验后恢复服务。

- 修复位置为 `engine/core/change/coordinator.py:148,153–155,660–663`。
- 回归测试对应 [Collective 模型](../../tests/framework/formal/models/Collective.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_waves.py::test_group_rebuild_uses_the_durable_mesh`。
