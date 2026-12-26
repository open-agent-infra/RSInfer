# 必需服务相互等待使两个单元永久 PENDING

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。B 需要 C，C 需要 B。两个服务都出现在清单中，但在空进程里没有单元能先加载。

存在性检查遗漏了启动顺序。对同一角色的必需服务边做拓扑检查，发现环时报告 `manifest.service_cycle`。可选服务形成的环仍允许在运行时回退。

- 修复位置为 [checks.py 第 159–190 行](../../engine/core/manifest/checks.py#L159-L190)。
- 回归测试对应 [Manifest 模型](../../tests/framework/formal/models/Manifest.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_planning.py::test_manifest_accepts_exactly_loadable_roles`。
