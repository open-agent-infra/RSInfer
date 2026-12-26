# 创建子进程期间，清理能删掉它即将加载的快照

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。两个不同进程从同一快照启动，在 `create_subprocess_exec` 挂起时执行保留数为 0 的清理。原实现会删除仍要使用的源码目录。

从检查快照到登记进程之间有异步空窗。用每次启动独有的运行目录登记在途快照，完成或失败时分别释放，清理时合并保留。

- 修复位置为 `engine/core/nodeagent/agent.py:162,302,336–350`。
- 回归测试对应 [Snapshots 模型](../../tests/framework/formal/models/Snapshots.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_storage.py::test_spawn_pins_until_process_registration`。
