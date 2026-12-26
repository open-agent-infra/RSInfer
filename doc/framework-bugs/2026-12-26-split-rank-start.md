# 扩容时新增 rank 和重启 rank 被拆在两个批次

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。从 1 扩到 2。重启 rank 0 的加载等待新 rank 1，协调者又在等待 rank 0 启动成功后才发起 rank 1。

原逻辑分别对重启和新起分组。合并后按角色构成一个并发启动批次，并分别保留两种撤回记录。

- 修复位置为 `engine/core/change/coordinator.py:672–682`。
- 回归测试对应 [Mesh 模型](../../tests/framework/formal/models/Mesh.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_waves.py::test_mesh_replacement_is_one_fenced_rendezvous`。
