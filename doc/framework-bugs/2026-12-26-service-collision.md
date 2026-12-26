# 同一角色的多个提供者通过了服务检查

2026-12-26 · Codex · 已修复

在 Linux 上以 `92223f6` 为基线。两个 worker 单元都声明 `a@1`，或一个单元声明宿主已有的 `proc.streams@1`。静态检查通过，运行时第二次提供服务会冲突。

原检查把名字并入集合，丢失了提供者。按角色记录名字到提供者的映射，并预填宿主服务。重复时报告 `manifest.service_conflict`。

包校验用一个合成的 worker 列出所有已安装模型。启用多模型安装时，部署按配方选择其中一个。校验按候选分别检查，避免把可选模型误判成同时加载的提供者。实际运行的拓扑仍拒绝同一角色中的两个 `model@1`。

- 修复位置为 [checks.py 第 140–174 行](../../engine/core/manifest/checks.py#L140-L174)。
- 回归测试对应 [Manifest 模型](../../tests/framework/formal/models/Manifest.tla)。按[完整流程](../../tests/framework/formal/README.md)生成轨迹后，运行 `uv run pytest tests/framework/formal/test_planning.py::test_service_exclusivity_includes_the_host`。
