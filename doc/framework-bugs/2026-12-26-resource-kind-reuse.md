# 同代重复 retain 能以不同退休种类复用资源

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。一个实例以同一名称和布局先申请 BACKING，再以 GRAPH 申请。原逻辑返回同一对象并沿用旧退休次序。

同一实例的快速返回还需匹配 kind。冲突走已有的 incompatible live lease 错误分支。

- 修复位置为 `engine/core/context/resources.py:97–100`。
- 回归测试对应 [Resources 模型](../../tests/framework/formal/models/Resources.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_context_model.py::test_repeated_claims_must_preserve_retirement_kind`。
