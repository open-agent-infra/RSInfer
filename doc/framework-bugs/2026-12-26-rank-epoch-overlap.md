# 旧组的慢 rank 退休前，新通信组已开始构造

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。2→3 或 3→2，令旧 rank 1 的 Stop 多等待一次事件循环。原实现允许 rank 0 在旧 rank 1 停止前启动新代。

各 rank 单独执行停后再起，缺少整组停止屏障。对需要替换的 collective 成员并发确认停止，然后启动同角色的候选组。

- 修复位置为 `engine/core/change/coordinator.py:676–682`。
- 回归测试对应 [Mesh 模型](../../tests/framework/formal/models/Mesh.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_waves.py::test_mesh_replacement_is_one_fenced_rendezvous`。
