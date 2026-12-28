# ROCm 设备被识别为 NVIDIA SM，热更新构建拿到错误目标

2026-12-28 · Codex · 已在候选分支修复

在 AMD Ryzen AI Max+ PRO 495 上，基线 `cfc7f06` 的包管理器已经识别 `gfx1151`，worker 仍报告 `sm_115`。PyTorch 的 HIP 后端也使用 `torch.cuda` 接口。直接拼接其设备属性中的 `major=11` 和 `minor=5` 会构造出错误的 NVIDIA 架构。这会影响按设备能力选择算子、构建任务分组和准备阶段的编译目标。

## 最小复现

在 ROCm PyTorch 环境中，从裸核心根目录执行。此探针只注册带架构限制的测试实现，检查目录选择，不执行测试算子。

```bash
PYTHONPATH=engine python - <<'PY'
from core.contracts.kernels import Definition, Implementation, Solution
from core.kernels.unit import KernelCatalog
from platforms.cuda_graph import CudaGraphPlatform
from platforms.torch_eager import TorchEagerPlatform

for platform in (TorchEagerPlatform(cuda=True), CudaGraphPlatform()):
    caps = platform.devices()[0].capabilities
    catalog = KernelCatalog(caps)
    catalog.register(Definition("probe@1", "target probe", "reference.probe"))
    for name, requires in (("reference", []), ("rocm", ["cuda", "gfx1151"]),
                           ("nvidia", ["cuda", "sm_115"])):
        solution = Solution(name + ".probe", "probe@1", "probe:fn",
                            requires=requires, capturable=True)
        catalog.register(Implementation(solution, lambda: 1))
    print(platform.info().name, caps, catalog.select("probe@1", {}, capture=True).solution)
PY
```

在[构建回归夹具](../../tests/framework/change/test_build_arch.py)中，将测试平台替换为 `TorchEagerPlatform(cuda=True)`，使 `toyc.built` 从 `v1` 重载到 `v2`。夹具直接发起 `Prepare`，由真实子进程执行 `toyc.builder:make` 并记录环境。两次使用同一块 GPU，未对运行中的服务执行框架热替换。

| 观测项 | 基线 | 修复后 |
| --- | --- | --- |
| eager 与图模式的架构能力 | `sm_115` | `gfx1151` |
| 目录选择的测试实现 | `nvidia.probe` | `rocm.probe` |
| 构建分组签名 | `cuda:115:20` | `rocm:gfx1151:20` |
| `RSINFER_BUILD_SM` / `TORCH_CUDA_ARCH_LIST` | `115` / `11.5` | 均未设置 |
| `PYTORCH_ROCM_ARCH` | 未设置 | `gfx1151` |
| 构建子进程可见设备数 | 0 | 0 |

## 修复与复验

`TorchEagerPlatform` 在 HIP 上读取每张卡的 `gcnArchName`，移除特性后缀并校验架构，保留兼容设备能力 `cuda`。图平台继承这份设备信息。无法识别架构时不构造 SM。宿主与变更参与者从同一个 `DeviceInfo` 获取构建目标，ROCm 子进程清除外层遗留的 NVIDIA 目标并隐藏设备。模型包无法修改宿主的签名或准备阶段传给子进程的环境，因此修复位于框架内，生效需要重启引擎。

- 在 `ghcr.io/asf0/strix-vllm:0.3.4` 中，PyTorch `2.14.0+rocm10.1.0` 的扩展工具生成了 `--offload-arch=gfx1151`。该推理镜像缺少 hipcc 所需的开发归档。
- 在 `vllm/vllm-openai-rocm:v0.33.0-rocm72` 中，准备阶段的子进程使用上述目标参数运行 `hipcc --genco` 编译一个最小 HIP 算子。用 `clang-offload-bundler` 解包后，`llvm-readobj` 确认 ELF 标记为 `EF_AMDGPU_MACH_AMDGCN_GFX1151`。该实验只验证构建目标。
- 使用[独立包的启动步骤](https://github.com/yangjingo/rsinfer-packages/blob/46d3457fcf1b95bce3c86231251bd202328b1f81/packages/kernels/qwen4-rocm/DESIGN.md)进行两次冷启动。官方 FP8 权重、TP1、4096 上下文、24 个 GDN 槽。引擎身份从 `0cb5f765e5e4` 变为 `acfd516a94b6`。两次均按 `required` 录制 1、2、4 三档图，回退原因为空，4 个并发中文请求均返回“北京”，流式请求正常结束。该包在基线上也能通过自身设备检查选择 ROCm 算子。本次验证不主张吞吐提升。

回归覆盖[平台探测](../../tests/framework/platforms/test_platforms.py)和[构建目标传递](../../tests/framework/change/test_build_arch.py)。CPU 上可运行以下命令。

```bash
uv run pytest -q tests/framework/platforms/test_platforms.py tests/framework/change/test_build_arch.py
uv run python tests/framework/formal/run.py --bootstrap --jobs 4 --replay
```
