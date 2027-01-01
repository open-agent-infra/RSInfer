"""Content-addressed CUDA builds. Prepare uses the worker's target without a visible device."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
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
_CUDA_ARCH_RE = re.compile(r"^(?:(?:sm|compute|lto)_[0-9]+[a-z]?|all|all-major|native)$")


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
    env = {k: v for k, v in os.environ.items() if k not in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")}
    return subprocess.check_output([path, "--version"], env=env, text=True) if path else command


def declared(unit: Path) -> tuple[Path, set[Path]]:
    manifest = load_manifest(unit / "unit.toml").unwrap()
    for root in unit.parents:
        if (root / "framework.toml").is_file():
            return root, build_files(root, unit, manifest.unit)
        if (root / "package.toml").is_file():
            return root, build_files(root, root, manifest.unit)
    return unit, build_files(unit, unit, manifest.unit)


def nvcc_path() -> str:
    cuda_home = os.environ.get("CUDA_HOME") or importlib.import_module("torch.utils.cpp_extension").CUDA_HOME
    return str(Path(cuda_home) / "bin/nvcc") if cuda_home else "nvcc"


def _parse_arch_flags(flags: Sequence[str], sm: str | None = None) -> tuple[bool, bool, list[str]]:
    has_arch = uses_native = False
    out: list[str] = []
    target = f"-gencode=arch=compute_{sm},code=sm_{sm}" if sm else ""
    it = iter(flags)
    for raw in it:
        opt, eq, val = raw.strip().partition("=")
        if not eq and (opt.startswith("-X") or (opt.startswith("--") and opt.endswith("-options"))):
            out.extend((raw,) if (nxt := next(it, None)) is None else (raw, nxt))
            continue
        if opt not in ("-arch", "--gpu-architecture", "-gencode", "--generate-code"):
            out.append(raw)
            continue
        arg = val if eq else next(it, None)
        clean, is_arch = (arg or "").strip(), opt in ("-arch", "--gpu-architecture")
        matched = bool(_CUDA_ARCH_RE.fullmatch(clean)) if is_arch else (
            "TORCH_EXTENSION_NAME" not in clean
            and any(p.startswith("arch=") and _CUDA_ARCH_RE.fullmatch(p[5:]) for p in clean.split(",")))
        if matched:
            native = clean == "native" if is_arch else "native" in re.split(r"[,=\[\]]", clean)
            has_arch, uses_native = True, uses_native or native
            if sm and native:
                rewritten = re.sub(r"(?<=[=\[,])native(?=$|[,\]])", f"sm_{sm}",
                                   re.sub(r"\barch=native\b", f"arch=compute_{sm}", clean))
                out.extend((target,) if is_arch else ((f"{opt}={rewritten}",) if eq else (opt, rewritten)))
                continue
        out.extend((raw,) if eq or arg is None else (raw, arg))
    return has_arch, uses_native, out + ([target] if sm and not has_arch else [])


def _flag_tokens(flags: object) -> list[str]:
    if isinstance(flags, str):
        return [flags]
    if isinstance(flags, Sequence) and not isinstance(flags, (bytes, bytearray)):
        return [t for item in flags for t in _flag_tokens(item)] + [""]
    return [""]


def _env_uses_native_arch() -> bool:
    return any(_parse_arch_flags([t.strip('"') for t in raw.split()])[1]
               for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS") if (raw := os.environ.get(k)))


def build_key(root: Path, inputs: set[Path], flags: object) -> str:
    """Exclude the snapshot directory: a different rank or prepare process may mount it elsewhere."""
    explicit_arch, native_arch, _ = _parse_arch_flags(_flag_tokens(flags))
    env_keys = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS") + (() if explicit_arch else ("TORCH_CUDA_ARCH_LIST",))
    native_arch |= (not explicit_arch and os.environ.get("TORCH_CUDA_ARCH_LIST") == "native") or _env_uses_native_arch()
    env: tuple[object, ...] = tuple(os.environ.get(k) for k in env_keys) + ((torch.cuda.is_available(),) if native_arch else ())
    abi = (torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi(), sys.implementation.cache_tag,
           capability(), _compiler(nvcc_path()), _compiler(os.environ.get("CXX", "c++")), env)
    digest = hashlib.sha256(repr((abi, flags)).replace(os.path.abspath(root) + "/", "").encode())
    for path in sorted(inputs):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:24]


def _check_includes(stage: Path, root: Path, inputs: set[Path]) -> None:
    deps = subprocess.check_output(["ninja", "-t", "deps"], cwd=stage, text=True)
    check_inputs(root, inputs, [str(p) for line in deps.splitlines()
                                if line.startswith("    ") and (n := line.strip()) and os.path.lexists(p := stage / n)])


def check_inputs(root: Path, inputs: set[Path], deps: Sequence[str]) -> set[Path]:
    root_abs, base, local = Path(os.path.abspath(root)), root.resolve(), set[Path]()
    for name in dict.fromkeys(d for d in deps if d.strip()):
        abs_raw = p if (p := Path(name)).is_absolute() else Path.cwd() / p
        if ".." not in abs_raw.parts and abs_raw.is_relative_to(root_abs):
            local.add(root / abs_raw.relative_to(root_abs))
        if abs_raw.name not in ("", ".", "..") and (parent := abs_raw.parent.resolve()).is_relative_to(base):
            local.add(root / (parent / abs_raw.name).relative_to(base))
        if (real := abs_raw.resolve()).is_relative_to(base):
            local.add(root / real.relative_to(base))
    if missing := sorted(str(p.relative_to(root)) for p in local - inputs):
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
    scan = build_key(root, set(sources), (args, inventory, "-M"))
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
            deps = subprocess.check_output([*command(source), "-M", "-MT", "unit", str(source)], text=True)
            # Relative -I depfile entries resolve against cwd in check_inputs without collapsing symlinks.
            linked.update(check_inputs(root, inputs, shlex.split(deps.partition(":")[2].replace("\\\n", " "))))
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
    if not torch.cuda.is_available() and _env_uses_native_arch():
        raise ValueError("NVCC_PREPEND_FLAGS/NVCC_APPEND_FLAGS cannot target 'native' without a visible CUDA device")
    abs_sources = tuple(Path(os.path.abspath(p)) for p in sources)
    abs_includes = [os.path.abspath(p) for p in extra_include_paths]
    root, inputs = declared(Path(os.path.abspath(unit))) if unit else (Path("/"), set(abs_sources))
    major, minor = capability()
    sm = f"{major}{minor}{'a' if major >= 9 else ''}"
    has_gen_code = any(Path(name).suffix in COMPILED_SUFFIXES for name in (generated or {}))
    flags = list(extra_cuda_cflags)
    if abs_sources or has_gen_code:
        # The depfile scanner and Ninja must see the same dialect, including on C++20-only LibTorch.
        if not any(f.startswith("-std=") for f in extra_cflags):
            extra_cflags = (*extra_cflags, "-std=c++20")
        if not any(f.startswith("-std=") for f in flags):
            flags.append("-std=c++20")
    _, _, flags = _parse_arch_flags(flags, sm)

    def command(source: Path) -> list[str]:
        includes = [f"-I{p}" for p in abs_includes]
        for path in [*cpp.include_paths("cuda"), sysconfig.get_path("include", scheme="posix_prefix")]:
            includes.extend(("-isystem", path))
        common = [f"-DTORCH_EXTENSION_NAME={prefix}", "-DTORCH_API_INCLUDE_EXTENSION_H", *includes]
        if source.suffix == ".cu":
            return [nvcc_path(), *common, *cpp.COMMON_NVCC_FLAGS, "-Xcompiler=-fPIC", *flags]
        return [cpp.get_cxx_compiler(), *common, "-fPIC", *extra_cflags]

    base = Path(os.path.abspath(cache_dir)) if cache_dir else Path(cpp._get_build_directory(prefix, False)).parent
    options = (tuple((k, v.encode()) for k, v in (generated or {}).items()),
               extra_cflags, flags, extra_ldflags, abs_includes)
    if unit and has_gen_code:
        # Generated sources only exist inside the staging directory, so their includes cannot be
        # dep-scanned here. Hash every declared input rather than a closure missing those headers.
        if missing := set(abs_sources) - inputs:
            raise ValueError(f"undeclared build_inputs: {sorted(missing)}")
        key = build_key(root, inputs, (abs_sources, options))
    elif unit:
        key = artifact_key(root, inputs, abs_sources, options, base, command)
    else:
        key = build_key(root, set(abs_sources), (abs_sources, options))
    name = f"{prefix}_{key}"
    directory = base / name

    def compile_module(stage: Path) -> None:
        files = list(abs_sources)
        for filename, text in (generated or {}).items():
            path = stage / filename
            path.write_text(text)
            if path.suffix in COMPILED_SUFFIXES:
                files.append(path)
        if unit and has_gen_code:
            for path in files:
                deps = subprocess.check_output([*command(path), "-M", "-MT", "unit", str(path)], cwd=stage, text=True)
                check_inputs(root, inputs, [str(stage / t) for t in shlex.split(deps.partition(":")[2].replace("\\\n", " "))])
        # cpp_extension.load would dlopen the private staging path before publication.
        cpp._write_ninja_file_and_build_library(
            name=name, sources=[str(p) for p in files], build_directory=str(stage), with_cuda=True,
            extra_include_paths=abs_includes, extra_cflags=list(extra_cflags),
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
