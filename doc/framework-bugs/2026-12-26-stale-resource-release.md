# 旧代释放回调能夺走已交接的资源

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。第 1 代在事务内释放，兼容的第 2 代接手同一个对象，再次执行第 1 代释放回调。原租约失去持有者，finish 将回收正在使用的对象。

释放原来直接清空 owner。释放时仅允许仍持有租约的实例清空该字段。测试直接驱动 Resources 返回的释放回调。

- 修复位置为 `engine/core/context/resources.py:104–110`。
- 回归测试对应 [Resources 模型](../../tests/framework/formal/models/Resources.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_context_model.py::test_stale_release_cannot_retire_the_winner`。
