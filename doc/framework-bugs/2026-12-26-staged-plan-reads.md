# 撤回分片预加载后仍残留 plan_build 依赖

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。新单元在第一片构造时读取配置并登记 plan，下一片前取消或让下一单元构造失败。`readers_of` 仍含已丢弃的第 1 代，重新加入同名单元会复用这个编号。

清理读取者时原来只删 startup 和 runtime 表。卸载时也移除该实例的 plan_build 记录，保留同一 plan 上其他实例的记录。

- 修复位置为 `engine/core/context/config.py:318–326`。
- 回归测试对应 [Slices 模型](../../tests/framework/formal/models/Slices.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_unit_lifecycle.py::test_every_slice_discards_all_candidate_effects`。
