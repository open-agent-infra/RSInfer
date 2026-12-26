"""Content-addressed CUDA builds. Prepare uses the worker's target without a visible device."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shlex
import sysconfig
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import torch

from core.common.build_lock import build_cached, build_lock
from core.common.manifest import build_files, load_manifest
from core.context.resources import native_handle

COMPILED_SUFFIXES = (".cu", ".cpp", ".cc")


def cuda_available() -> bool:
    return bool(os.environ.get("RSINFER_BUILD_SM")) or torch.cuda.is_available()


def capability() -> tuple[int, int]:
    if sm := os.environ.get("RSINFER_BUILD_SM"):
        return divmod(int(sm), 10)
    return torch.cuda.get_device_capability()


def multiprocessors(device: int | None = None) -> int:
    if count := os.environ.get("RSINFER_BUILD_SMS"):
        return int(count)
    return torch.cuda.get_device_properties(device).multi_processor_count


@cache
def _compiler(command: str) -> str:
    path = shutil.which(command)
    return subprocess.check_output([path, "--version"], text=True) if path else command


def declared(unit: Path) -> tuple[Path, set[Path]]:
    manifest = load_manifest(unit / "unit.toml").unwrap()
    for root in unit.parents:
        if (root / "framework.toml").is_file():
            return root, build_files(root, unit, manifest.unit)
        if (root / "package.toml").is_file():
            return root, build_files(root, root, manifest.unit)
    return unit, build_files(unit, unit, manifest.unit)


def nvcc_path() -> str:
    return str(Path(os.environ["CUDA_HOME"]) / "bin/nvcc") if "CUDA_HOME" in os.environ else "nvcc"


def build_key(root: Path, inputs: set[Path], flags: object) -> str:
    """Exclude the snapshot directory: a different rank or prepare process may mount it elsewhere."""
    nvcc = Path(os.environ["CUDA_HOME"]) / "bin/nvcc" if "CUDA_HOME" in os.environ else "nvcc"
    env = tuple(os.environ.get(k) for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "TORCH_CUDA_ARCH_LIST"))
    abi = (torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi(), sys.implementation.cache_tag,
           capability(), _compiler(str(nvcc)), _compiler(os.environ.get("CXX", "c++")), env)
    digest = hashlib.sha256(repr((abi, flags)).replace(str(root) + "/", "").encode())
    for path in sorted(inputs):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:24]


def _check_includes(stage: Path, root: Path, inputs: set[Path]) -> None:
    deps = subprocess.check_output(["ninja", "-t", "deps"], cwd=stage, text=True)
    check_inputs(root, inputs, [line.strip() for line in deps.splitlines() if line.startswith("    ")])


def check_inputs(root: Path, inputs: set[Path], deps: Sequence[str]) -> set[Path]:
    local = {Path(os.path.normpath(name)) for name in deps}
    local = {p for p in local if p.is_relative_to(root)}
    missing = sorted(str(p.relative_to(root)) for p in local - inputs)
    if missing:
        raise ValueError(f"undeclared build_inputs: {missing}")
    return local


def artifact_key(root: Path, inputs: set[Path], sources: Sequence[Path], flags: object,
                 cache: Path, command: Callable[[Path], Sequence[str]]) -> str:
    """Reuse compiler depfiles across ranks. Only linked inputs belong in the library key."""
    if missing := set(sources) - inputs:
        raise ValueError(f"undeclared build_inputs: {sorted(missing)}")
    args = (sources, flags)
    if not sources:
        return build_key(root, set(), args)
    # A newly declared header can shadow an existing include. Re-scan without
    # changing the artifact identity if the compiler resolves the same closure.
    inventory = sorted(str(p.relative_to(root)) for p in inputs)
    scan = build_key(root, set(sources), (args, inventory))
    directory = cache / ".deps" / scan
    with build_lock(directory):
        record = directory / "inputs.json"
        if record.is_file():
            previous, names = json.loads(record.read_bytes())
            linked = {root / name for name in names}
            if linked <= inputs and previous == build_key(root, linked, args):
                return previous
        linked = set(sources)
        for source in sources:
            deps = subprocess.check_output([*command(source), "-MM", "-MT", "unit", str(source)], text=True)
            names = shlex.split(deps.partition(":")[2].replace("\\\n", " "))
            # Relative -I paths produce depfile names relative to the compiler's working directory.
            if root.is_absolute():
                names = [os.path.abspath(name) for name in names]
            linked.update(check_inputs(root, inputs, names))
        key = build_key(root, linked, args)
        tmp = directory / "inputs.tmp"
        tmp.write_text(json.dumps([key, sorted(str(p.relative_to(root)) for p in linked)]))
        tmp.replace(record)
        return key


def extension(prefix: str, sources: Sequence[Path], *, unit: Path | None = None,
              generated: Mapping[str, str] | None = None, cache_dir: Path | None = None,
              extra_cflags: Sequence[str] = (), extra_cuda_cflags: Sequence[str] = ("-O3",),
              extra_ldflags: Sequence[str] = (), extra_include_paths: Sequence[str] = ()) -> Any:
    cpp: Any = importlib.import_module("torch.utils.cpp_extension")

    root, inputs = declared(unit) if unit else (Path("/"), set(sources))
    major, minor = capability()
    sm = f"{major}{minor}{'a' if major >= 9 else ''}"
    flags = list(extra_cuda_cflags)
    if sources or any(Path(name).suffix in COMPILED_SUFFIXES for name in (generated or {})):
        # The depfile scanner and Ninja must see the same dialect, including on C++20-only LibTorch.
        if not any(f.startswith("-std=") for f in extra_cflags):
            extra_cflags = (*extra_cflags, "-std=c++20")
        if not any(f.startswith("-std=") for f in flags):
            flags.append("-std=c++20")
    if not any("arch=" in flag for flag in flags):
        flags.append(f"-gencode=arch=compute_{sm},code=sm_{sm}")

    def command(source: Path) -> list[str]:
        includes = [f"-I{p}" for p in extra_include_paths]
        for path in [*cpp.include_paths("cuda"), sysconfig.get_path("include", scheme="posix_prefix")]:
            includes.extend(("-isystem", path))
        common = [f"-DTORCH_EXTENSION_NAME={prefix}", "-DTORCH_API_INCLUDE_EXTENSION_H", *includes]
        if source.suffix == ".cu":
            return [nvcc_path(), *common, *cpp.COMMON_NVCC_FLAGS, "-Xcompiler=-fPIC", *flags]
        return [cpp.get_cxx_compiler(), *common, "-fPIC", *extra_cflags]

    base = cache_dir or Path(cpp._get_build_directory(prefix, False)).parent
    options = (generated, extra_cflags, flags, extra_ldflags, extra_include_paths)
    if unit and any(Path(name).suffix in COMPILED_SUFFIXES for name in (generated or {})):
        # Generated sources only exist inside the staging directory, so their includes cannot be
        # dep-scanned here. Hash every declared input rather than a closure missing those headers.
        if missing := set(sources) - inputs:
            raise ValueError(f"undeclared build_inputs: {sorted(missing)}")
        key = build_key(root, inputs, (sources, options))
    elif unit:
        key = artifact_key(root, inputs, sources, options, base, command)
    else:
        key = build_key(root, set(sources), (sources, options))
    name = f"{prefix}_{key}"
    directory = base / name

    def compile_module(stage: Path) -> None:
        files = list(sources)
        for filename, text in (generated or {}).items():
            path = stage / filename
            path.write_text(text)
            if path.suffix in COMPILED_SUFFIXES:
                files.append(path)
        # cpp_extension.load would dlopen the private staging path before publication.
        cpp._write_ninja_file_and_build_library(
            name=name, sources=[str(p) for p in files], build_directory=str(stage), with_cuda=True,
            extra_include_paths=list(extra_include_paths), extra_cflags=list(extra_cflags),
            extra_cuda_cflags=flags, extra_ldflags=list(extra_ldflags), verbose=False,
            extra_sycl_cflags=[], with_sycl=False)
        if unit:
            _check_includes(stage, root, inputs)

    def load_module(path: Path) -> Any:
        spec = importlib.util.spec_from_file_location(name, str(path))
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    module = native_handle(name, lambda: build_cached(directory, name + ".so", compile_module, load_module))
    print(f"native ready: {name} sm_{sm}", file=sys.stderr, flush=True)
    return module
