# 原生扩展的路径声明和模块声明产生不同升级结果

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。单元声明 `shared.fast`，修改单元目录外的 `shared/fast.abi3.so`，原计划漏掉重启。反向用文件路径声明、按模块名重载，运行时也放行。

静态检查、规划和运行时原来直接比较两种名字。将文件路径去掉 ABI 标记并转成导入名，同时保留精确路径匹配。普通进程重启，控制单元升级到重启引擎。

- 修复位置为 `engine/core/common/manifest.py:44–49`、`engine/core/manifest/checks.py:274–287`、`engine/core/deps/planner.py:292–304` 和 `engine/unit/runtime/runtime.py:736–749`。
- 回归测试对应 [Impact 模型](../../tests/framework/formal/models/Impact.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_planning.py::test_shared_native_declared_by_module_restarts_its_consumer`。
