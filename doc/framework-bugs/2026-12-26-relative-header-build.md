# 使用相对 include 目录时，修改已声明的传递头文件仍复用了旧构建键

- 日期为 2026-12-26，报告人为 Codex，状态为已修复。
- 验证目标是变更准备期的原生库缓存。基线为 `92223f6`。在 Linux 临时源码树直接调用平台构建入口，用真实 `c++ -MM` 模拟两次快照的依赖扫描，省去启动推理进程。
- 实验用同一源码根和缓存，工作目录是源码根。声明 `a.cpp`、`include/a.h`、`include/leaf.h`。源文件包含 `<a.h>`，后者包含 `"leaf.h"`。使用 `-Iinclude` 编译，只改 `leaf.h` 的内容。
- 修改前后 `artifact_key` 相同。编译器返回相对路径，`check_inputs` 用绝对源码根过滤本地依赖时把两个头文件都漏掉，后续准备任务命中旧缓存。包作者已经声明完整输入，依赖扫描及复用决定在 `platforms.torch_eager.build` 中完成。
- 平台现在按编译器工作目录展开相对路径，再校验声明并对实际依赖求键。修复位于 [build.py 第 114–118 行](../../engine/platforms/torch_eager/build.py#L114-L118)，只影响依赖扫描缓存未命中的路径。修改已引用的传递头会更新键，修改未引用的文件保持原键，遗漏声明会报错。
- 复现命令为 `uv run pytest -q tests/framework/formal/test_artifact_model.py -k transitive_header`。相对目录和绝对目录两组都通过。旧版本可以用绝对 include 目录规避，修复涉及 `engine/framework.toml` 的平台模块，部署时需重启引擎。
