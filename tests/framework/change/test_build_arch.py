"""The build step's target architecture comes from the platform's device report (change.md §4.6).
A CUDA device that reports no usable ``sm_`` capability fails the change with that diagnostic;
before, ``next()`` without a default raised ``StopIteration`` inside the build iterator, which
PEP 479 turned into an opaque ``RuntimeError`` (and a bare ``sm_`` entry an ``IndexError``)."""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path
from typing import Any

import msgspec
import pytest
import torch

from core.change.protocol import Prepare
from core.change.types import ProcActions
from core.common.ids import Identity
from core.common.result import Failed, Ok, Result
from core.supervisor.protocol import ProcSpec
from platforms.base import DeviceInfo
from platforms.fake import FakePlatform
from platforms.torch_eager import build as torch_build
from tests.framework.change.harness import Capture
from tests.framework.support import PROC, spec, write_tree
from unit.runtime import ProcessPlan, ReloadPlan
from unit.runtime.host import ProcessHost

REPO = Path(__file__).resolve().parents[3]


class _FirstReply(Capture):
    """As the real ``Deferred``: the first reply wins; ``_rollback`` re-resolves the prepare reply."""

    def resolve(self, result: Result[msgspec.Struct]) -> None:
        if self.result is None:
            super().resolve(result)


BUILT = spec("toyc.built", "toyc.built:Built", process=["worker"], build="toyc.builder:make")

UNIT = """
class Built:
    def __init__(self, ctx, config):
        pass
"""

BUILDER = """
import os


def make():
    with open(os.environ["TOYC_ARCH_LOG"], "a") as f:
        f.write(",".join(os.environ.get(k, "") for k in
                         ("RSINFER_BUILD_SM", "RSINFER_BUILD_SMS", "TORCH_CUDA_ARCH_LIST",
                          "PYTORCH_ROCM_ARCH", "HIP_VISIBLE_DEVICES")) + "\\n")
"""


class _Reporting(FakePlatform):
    """The fake platform, reporting the capabilities under test."""

    def __init__(self, capabilities: list[str]) -> None:
        super().__init__()
        self._reported = DeviceInfo(0, "stub", 1 << 30, capabilities, 8)

    def devices(self) -> list[DeviceInfo]:
        return [self._reported]


@pytest.fixture(autouse=True)
def _no_outer_arch(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("RSINFER_BUILD_SM", "RSINFER_BUILD_SMS", "TORCH_CUDA_ARCH_LIST",
                "PYTORCH_ROCM_ARCH", "HIP_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)


def _host(tmp_path: Path, capabilities: list[str], monkeypatch: pytest.MonkeyPatch) -> ProcessHost:
    v1 = write_tree(tmp_path / "snaps" / "v1" / "engine", {"toyc/built.py": UNIT})
    v2 = write_tree(tmp_path / "snaps" / "v2" / "engine", {"toyc/built.py": UNIT, "toyc/builder.py": BUILDER})
    (v2 / "core").symlink_to(REPO / "engine" / "core")  # the step runs ``python -m core.change.build``
    plan = ProcessPlan(PROC, Identity("v1"), [BUILT], code_root=str(v1))
    host = ProcessHost(ProcSpec(PROC, Identity("v1"), plan, "unused", "127.0.0.1"))
    monkeypatch.setattr(host.rpc, "defer", _FirstReply)
    host.runtime.load_process_plan(plan).unwrap()
    host.runtime.platform = _Reporting(capabilities)
    return host


def _prepare(host: ProcessHost) -> Result[msgspec.Struct]:
    actions = ProcActions(PROC, reload=ReloadPlan(changed_modules=["toyc.built"], units_to_reload=[BUILT]))
    msg = Prepare(1, Identity("v2"), actions, 30)
    result = host.handlers[type(msg)](host.registry.wrap(msg, host.me), msg)
    assert isinstance(result, _FirstReply)
    deadline = time.monotonic() + 10
    while result.result is None and time.monotonic() < deadline:
        host.participant.tick()
        time.sleep(0.02)
    assert result.result is not None, "no reply within the safe points"
    return result.result


@pytest.mark.parametrize("capabilities", [["cuda"], ["cuda", "sm_"], ["cuda", "sm_9"], ["cuda", "sm_90a"],
                                            ["cuda", "gfx"], ["cuda", "gfx90a;gfx942"]])
def test_a_cuda_device_without_an_sm_report_fails_the_change_with_that_diagnostic(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capabilities: list[str]) -> None:
    log = tmp_path / "arch.log"
    monkeypatch.setenv("TOYC_ARCH_LOG", str(log))
    host = _host(tmp_path, capabilities, monkeypatch)
    try:
        r = _prepare(host)
        assert isinstance(r, Failed), r
        reasons = [d.reason for d in r.diagnostics]
        assert any("no sm_ architecture reported for CUDA device" in reason for reason in reasons), reasons
        assert not any("StopIteration" in reason or "IndexError" in reason for reason in reasons), reasons
        assert any(d.code == "change.build_failed" for d in r.diagnostics), r.diagnostics
        assert not log.exists()  # no builder was launched
        assert host.participant.change is None and not host.paused  # rolled back, serving again
    finally:
        host.shutdown()


def test_a_reported_sm_reaches_the_builders_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "arch.log"
    monkeypatch.setenv("TOYC_ARCH_LOG", str(log))
    host = _host(tmp_path, ["cuda", "sm_90"], monkeypatch)
    try:
        assert host._device_arch() == "cuda:90:8"
        r = _prepare(host)
        assert isinstance(r, Ok), r
        assert log.read_text().splitlines() == ["90,8,9.0,,"]
    finally:
        host.shutdown()


@pytest.mark.covers(edges=("ctrl",), ladder=(5,), kinds=("framework",))
@pytest.mark.parametrize("target", ["gfx1151", "gfx90a"])
def test_a_gfx_build_uses_the_checked_in_target_and_no_sm(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    log = tmp_path / "arch.log"
    monkeypatch.setenv("TOYC_ARCH_LOG", str(log))
    monkeypatch.setenv("RSINFER_BUILD_SM", "90")
    monkeypatch.setenv("RSINFER_BUILD_SMS", "100")
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "9.0")
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx942")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    host = _host(tmp_path, ["cuda", target, "cuda_graph"], monkeypatch)
    try:
        assert host._device_arch() == f"rocm:{target}:8"
        result = _prepare(host)
        assert isinstance(result, Ok), result
        assert log.read_text().splitlines() == [f",,,{target},"]
    finally:
        host.shutdown()


def test_a_device_without_cuda_builds_without_arch_variables(tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "arch.log"
    monkeypatch.setenv("TOYC_ARCH_LOG", str(log))
    host = _host(tmp_path, ["vmm", "graph"], monkeypatch)
    try:
        r = _prepare(host)
        assert isinstance(r, Ok), r
        assert log.read_text().splitlines() == [",,,,"]
    finally:
        host.shutdown()


def _stub_ext(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    monkeypatch.setenv("RSINFER_BUILD_SM", "90")
    for k, v in (("_compiler", lambda c: c), ("native_handle", lambda _n, m: m()),
                 ("build_cached", lambda d, _f, b, _l: (d.mkdir(parents=True, exist_ok=True), b(d), d.name)[2])):
        monkeypatch.setattr(torch_build, k, v)
    cpp = importlib.import_module("torch.utils.cpp_extension")
    monkeypatch.setattr(cpp, "_write_ninja_file_and_build_library", lambda **kw: calls.append(kw))
    monkeypatch.setattr(cpp, "include_paths", lambda *_a, **_kw: [])
    return calls


@pytest.mark.covers(edges=("decl",), kinds=("framework",))
@pytest.mark.parametrize(("flags", "expected"), [
    (["-gencode=arch=compute_90a,code=sm_90a"], True), (["-gencode", "arch=compute_90,code=sm_90"], True),
    (["--generate-code=arch=compute_90,code=[sm_90,compute_90]"], True), (["--gpu-architecture", "sm_90"], True), (["-Xcompiler", "-fPIC", "-arch", "sm_90"], True),
    (["-O3"], False), (["-DTORCH_EXTENSION_NAME_arch=1"], False), (["-Xcompiler", "-arch=sm_90"], False),
    (["--archive-options", "-arch=sm_90"], False), (["-arch", "x86_64"], False), (["-gencode=arch=compute_90,code=TORCH_EXTENSION_NAME"], False),
])
def test_parse_arch_flags_and_pytorch_suppression(flags: list[str], expected: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    cpp: Any = importlib.import_module("torch.utils.cpp_extension")
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "9.0")
    assert torch_build._parse_arch_flags(flags)[0] is expected and (not expected or cpp._get_cuda_arch_flags(flags) == [])


@pytest.mark.covers(edges=("decl",), kinds=("framework",))
def test_build_key_arch_list_scoping_and_native_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = write_tree(tmp_path, {"k.cu": "__global__ void k() {}\n"}) / "k.cu"
    _stub_ext(monkeypatch)
    key = lambda f, a: (monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", a) if a else monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False),
                        torch_build.build_key(tmp_path, {src}, f))[1]
    assert all(len({key(f, None), key(f, "9.0"), key(f, "8.0;9.0+PTX")}) == 1 for f in (["-gencode=arch=compute_90a,code=sm_90a"], ["-arch", "sm_90"], (src, "-gencode", "arch=compute_90,code=sm_90")))
    assert all(len({key(f, None), key(f, "9.0"), key(f, "8.0;9.0+PTX")}) == 3 for f in (["-O3"], ["-DTORCH_EXTENSION_NAME_arch=1"], ["-Xcompiler", "-arch=sm_90"], (("-arch", "x86_64"), ["-O3"])))
    for f, k, v, split in ((["-arch=native"], "", "", True), (["-gencode=arch=native,code=native"], "", "", True), (["-O3"], "TORCH_CUDA_ARCH_LIST", "native", True),
                           (["-gencode=arch=compute_90a,code=sm_90a"], "NVCC_APPEND_FLAGS", "--gpu-architecture native", True),
                           (["-gencode=arch=compute_90a,code=sm_90a"], "NVCC_APPEND_FLAGS", "-Xcompiler -arch=native", False)):
        with monkeypatch.context() as mp:
            if k:
                mp.setenv(k, v)
            keys = [mp.setattr(torch.cuda, "is_available", lambda a=av: a) or torch_build.build_key(tmp_path, {src}, f) for av in (False, True)]
            assert (keys[0] != keys[1]) is split


@pytest.mark.covers(edges=("decl",), kinds=("framework",))
def test_extension_normalizes_native_and_rejects_headless_nvcc_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls, src = _stub_ext(monkeypatch), write_tree(tmp_path, {"k.cu": "__global__ void k() {}\n"}) / "k.cu"
    ext = lambda fl: torch_build.extension("demo", [src], cache_dir=tmp_path / "c", extra_cuda_cflags=fl)
    for extra in (["-O3"], ["-DTORCH_EXTENSION_NAME_arch=1"], ["-arch=native"], ["--gpu-architecture", "native"], ["-gencode=arch=native,code=native"], ["-Xarchive", "-arch=native"]):
        calls.clear()
        monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "9.0")
        kh = ext(extra)
        monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
        assert kh == ext(extra) and "-gencode=arch=compute_90a,code=sm_90a" in calls[0]["extra_cuda_cflags"]
        assert extra[0] == "-Xarchive" or all("native" not in fl for fl in calls[0]["extra_cuda_cflags"])
    ext(["-gencode", "arch=compute_80,code=sm_80"])
    assert "-gencode=arch=compute_90a,code=sm_90a" not in calls[-1]["extra_cuda_cflags"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("NVCC_PREPEND_FLAGS", "-arch=native")
    with pytest.raises(ValueError, match="native"):
        ext(["-O3"])


@pytest.mark.covers(edges=("decl",), kinds=("framework",))
def test_compiler_probe_and_nvcc_path_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cpp: Any = importlib.import_module("torch.utils.cpp_extension")
    seen: list[dict[str, str]] = []
    torch_build._compiler.cache_clear()
    monkeypatch.setenv("NVCC_PREPEND_FLAGS", '-DOPEN="')
    monkeypatch.setenv("NVCC_APPEND_FLAGS", "-arch=native")
    monkeypatch.setattr(torch_build.shutil, "which", lambda cmd: f"/fake/bin/{cmd}")
    monkeypatch.setattr(torch_build.subprocess, "check_output", lambda _c, *, env, text: (seen.append(env), "nvcc 13\n")[1])
    try:
        assert torch_build._compiler("nvcc_probe") == "nvcc 13\n"
    finally:
        torch_build._compiler.cache_clear()
    assert seen and not ({"NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"} & seen[0].keys())
    tc, ec, src = str(tmp_path / "tc"), str(tmp_path / "ec"), write_tree(tmp_path, {"k.cu": ""}) / "k.cu"
    for env_h, cpp_h, want in ((ec, tc, f"{ec}/bin/nvcc"), (None, tc, f"{tc}/bin/nvcc"), (None, None, "nvcc")):
        monkeypatch.setattr(cpp, "CUDA_HOME", cpp_h)
        monkeypatch.setenv("CUDA_HOME", env_h) if env_h else monkeypatch.delenv("CUDA_HOME", raising=False)
        assert torch_build.nvcc_path() == want
    _stub_ext(monkeypatch)
    monkeypatch.setattr(cpp, "CUDA_HOME", tc)
    assert torch_build.build_key(tmp_path, {src}, ["-gencode=arch=compute_90a,code=sm_90a"]) == (
        monkeypatch.setenv("CUDA_HOME", tc) or torch_build.build_key(tmp_path, {src}, ["-gencode=arch=compute_90a,code=sm_90a"]))


@pytest.mark.covers(edges=("decl",), kinds=("framework",))
def test_check_inputs_and_artifact_key_dash_m(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = write_tree(tmp_path / "real", {"toy/run.cu": "#include <val.cuh>\n", "inc/val.cuh": "#define V 1\n", "deep/nested/hdr.h": "#define H 1\n", "inc/secret.cuh": "#define S 1\n"})
    (real / "deep/nested/target").mkdir()
    (real / "toy/dir_link").symlink_to(real / "deep/nested/target")
    (link := tmp_path / "link").symlink_to(real)
    inputs, src, hdr = {link / "toy/run.cu", link / "inc/val.cuh", link / "deep/nested/hdr.h"}, real / "toy/run.cu", real / "inc/val.cuh"
    monkeypatch.chdir(real)
    assert torch_build.check_inputs(link, inputs, ["/usr/include/stdio.h", "inc/val.cuh", str(real / "toy/../toy/run.cu"), str(link / "toy/dir_link/../hdr.h")]) == inputs
    monkeypatch.setattr(torch_build.subprocess, "check_output", lambda *_a, **_kw: f"k.o: #deps 1\n    {src}\n    {real / 'ghost.h'}\n    \n")
    torch_build._check_includes(tmp_path, link, inputs)
    with pytest.raises(ValueError, match="undeclared build_inputs: \\['inc/secret.cuh'\\]"):
        torch_build.check_inputs(link, inputs, [str(real / "inc/secret.cuh")])
    _stub_ext(monkeypatch)
    monkeypatch.setattr(torch_build.subprocess, "check_output", lambda cmd, **_kw: f"unit: {src} /usr/include/stdio.h {hdr}\n" if "-M" in cmd and "-MM" not in cmd else "")
    ak = lambda inp: torch_build.artifact_key(real, inp, [src], ("-isystem", str(real / "inc"), "-gencode=arch=compute_90a,code=sm_90a"), tmp_path / "cache", lambda _s: ["nvcc"])
    k1 = ak({src, hdr})
    assert json.loads(next((tmp_path / "cache/.deps").glob("*/inputs.json")).read_text()) == [k1, ["inc/val.cuh", "toy/run.cu"]]
    hdr.write_text("#define V 2\n")
    assert ak({src, hdr}) != k1
    with pytest.raises(ValueError, match="undeclared build_inputs: \\['inc/val.cuh'\\]"):
        ak({src})


@pytest.mark.covers(edges=("decl",), kinds=("framework",))
def test_generated_compiled_source_scans_headers_and_preserves_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls, unit = _stub_ext(monkeypatch), Path("pkg/toy")
    write_tree(tmp_path / "pkg", {"package.toml": "", "inc/v1/val.h": "#define V 1\n", "toy/extra.cpp": "int f() { return 1; }\n",
                                  "toy/unit.toml": '[unit]\nid = "toy.g"\nkind = "logic"\nprocess = ["worker"]\nentry = "t:U"\nbuild_inputs = ["toy/extra.cpp"]\n'})
    (tmp_path / "pkg/inc/v1/nested").mkdir()
    (tmp_path / "pkg/inc/dir").symlink_to("v1/nested")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch_build, "_check_includes", lambda *_a: None)
    gen = lambda g: torch_build.extension("g", [unit / "extra.cpp"], unit=unit, generated=g, cache_dir=Path("c"), extra_include_paths=["pkg/inc"])
    monkeypatch.setattr(torch_build.subprocess, "check_output", lambda cmd, *, cwd, text: f"unit: {cmd[-1]}{' ' + str(tmp_path / 'pkg/inc/dir/../val.h') if Path(cmd[-1]).name == 'run.cu' else ''}\n" if "-M" in cmd and cwd.is_absolute() and text else "")
    with pytest.raises(ValueError, match="undeclared build_inputs: \\['inc/v1/val.h'\\]"):
        gen({"run.cu": "#include <dir/../val.h>\n"})
    monkeypatch.setattr(torch_build.subprocess, "check_output", lambda cmd, **_kw: f"unit: {cmd[-1]}\n")
    assert gen({"a.cpp": "int a;\n", "b.cpp": "int b;\n"}) != gen({"b.cpp": "int b;\n", "a.cpp": "int a;\n"})
    assert calls[0]["extra_include_paths"] == [str(tmp_path / "pkg/inc")] and calls[0]["sources"][0] == str(tmp_path / "pkg/toy/extra.cpp")


@pytest.mark.covers(edges=("decl",), kinds=("framework",))
@pytest.mark.parametrize(("include_line", "args"), [
    ("#include <a.h>\n", ["c++", "-I../include"]),
    ('#include "../include/a.h"\n', ["c++"]),
], ids=["dash_I_parent", "quoted_parent"])
def test_symlink_overlay_parent_traversal_tracks_declared_headers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_line: str, args: list[str]) -> None:
    from deploy.pkg.workspace import _overlay_tree

    monkeypatch.setenv("RSINFER_BUILD_SM", "70")
    cache = tmp_path / "cache"

    def key(ver: str, hdr_body: str, *, omit_header: bool = False) -> str:
        pkg = write_tree(tmp_path / f"pkg_{ver}", {"toy/src/a.cpp": include_line, "toy/include/a.h": hdr_body})
        snap = tmp_path / f"snap_{ver}"
        _overlay_tree(pkg, snap, mode="symlink", owner_label="toy-pkg", file_owners={}, managed={})
        src, hdr = snap / "toy/src/a.cpp", snap / "toy/include/a.h"
        assert hdr.is_symlink() and not hdr.resolve().is_relative_to(snap.resolve())
        monkeypatch.chdir(src.parent)
        declared = {src} if omit_header else {src, hdr}
        return torch_build.artifact_key(snap, declared, [src], args, cache, lambda _s: args)

    k1 = key("v1", "int x = 1;\n")
    assert json.loads(next((cache / ".deps").glob("*/inputs.json")).read_text()) == [k1, ["toy/include/a.h", "toy/src/a.cpp"]]
    assert key("v2", "int x = 2;\n") != k1
    with pytest.raises(ValueError, match="undeclared build_inputs: \\['toy/include/a.h'\\]"):
        key("v3", "int x = 3;\n", omit_header=True)

    # dir_symlink/.. resolves through the directory symlink while preserving file-level symlink identity.
    ext = write_tree(tmp_path / "ext", {"outside.h": "int o;\n", "hdr.h": "int h;\n"})
    (ext / "sub").mkdir()
    root = write_tree(tmp_path / "ws", {"toy/src.cpp": ""})
    (root / "deep/nested/target").mkdir(parents=True)
    (root / "deep/nested/hdr.h").symlink_to(ext / "hdr.h")
    (root / "toy/dir_link").symlink_to(root / "deep/nested/target")
    (root / "toy/ext_link").symlink_to(ext / "sub")
    monkeypatch.chdir(root)
    assert torch_build.check_inputs(root, {root / "deep/nested/hdr.h"}, ["toy/dir_link/../hdr.h", "toy/ext_link/../outside.h"]) == {
        root / "deep/nested/hdr.h",
    }
    with pytest.raises(ValueError, match="undeclared build_inputs: \\['deep/nested/hdr.h'\\]"):
        torch_build.check_inputs(root, set(), ["toy/dir_link/../hdr.h"])
