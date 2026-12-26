"""Native build-key closure and Linux publication over real files and lock descriptors."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from threading import Barrier, Event

import pytest

from core.common.build_lock import build_cached
from platforms.torch_eager import build


@pytest.mark.parametrize("crash", [True, False])
def test_waiters_never_load_a_stage_or_partial_file(tmp_path: Path, crash: bool) -> None:
    root = tmp_path / "one-key"
    root.mkdir()
    artifact = root / "native.so"
    lock = root / ".rsinfer-build.lock"
    if crash:
        child = subprocess.run([sys.executable, "-c", """
from pathlib import Path
import os, sys
from core.common.build_lock import build_cached
def build(stage):
    (stage / "native.so").write_bytes(b"partial")
    os._exit(7)
build_cached(Path(sys.argv[1]), "native.so", build, Path.read_bytes)
""", str(root)], env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3]/"engine")})
        assert child.returncode == 7 and not artifact.exists()
        assert len(list(root.glob(".stage-*"))) == 1
    else:
        artifact.write_bytes(b"unloadable")
    lock.touch(exist_ok=True)
    inode = lock.stat().st_ino
    issued = Barrier(4)
    entered, publish = Event(), Event()
    built: list[Path] = []
    loaded: list[Path] = []

    def compile_once(stage: Path) -> None:
        built.append(stage)
        assert stage.parent == root and stage.name.startswith(".stage-")
        assert list(root.glob(".stage-*")) == [stage]
        lib = stage / artifact.name
        lib.write_bytes(b"partial")
        entered.set()
        assert publish.wait(3)
        lib.write_bytes(b"complete")

    def load(path: Path) -> bytes:
        assert path == artifact
        data = path.read_bytes()
        if data == b"unloadable":
            raise ImportError("bad cached module")
        loaded.append(path)
        return data

    def client() -> bytes:
        issued.wait(5)
        return build_cached(root, artifact.name, compile_once, load)

    with ThreadPoolExecutor(4) as pool:
        waiting = [pool.submit(client) for _ in range(4)]
        try:
            assert entered.wait(3)
            assert not artifact.exists() and not loaded and len(built) == 1
        finally:
            publish.set()
        assert [f.result(5) for f in waiting] == [b"complete"]*4
    assert lock.stat().st_ino == inode and not list(root.glob(".stage-*"))
    assert len(built) == 1 and loaded == [artifact]*4


def test_failed_link_is_not_published(tmp_path: Path) -> None:
    def fail(stage: Path) -> None:
        (stage / "x").write_bytes(b"partial")
        raise RuntimeError("link")

    with pytest.raises(RuntimeError, match="link"):
        build_cached(tmp_path, "x", fail, Path.read_bytes)
    assert not list(tmp_path.glob(".stage-*")) and not (tmp_path / "x").exists()


@pytest.mark.parametrize("relative", [False, True])
def test_transitive_header_with_real_depfiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              relative: bool) -> None:
    monkeypatch.setenv("RSINFER_BUILD_SM", "70")
    root, cache = tmp_path/"root", tmp_path/"cache"
    inc = root / "include"
    inc.mkdir(parents=True)
    monkeypatch.chdir(root)
    source, header, leaf, unused = root/"a.cpp", inc/"a.h", inc/"leaf.h", inc/"unused.h"
    source.write_text("#include <a.h>\n")
    header.write_text('#include "leaf.h"\n')
    leaf.write_text("int x;\n")
    unused.write_text("int unused;\n")
    declared = {source, header, leaf, unused}
    args = ["c++", "-Iinclude" if relative else f"-I{inc}"]
    scans = []

    def command(path: Path) -> list[str]:
        scans.append(path)
        return args

    def key() -> str:
        return build.artifact_key(root, declared, [source], args, cache, command)

    first = key()
    unused.write_text("int changed;\n")
    assert key() == first and len(scans) == 1
    leaf.write_text("long x;\n")
    assert key() != first and len(scans) == 2
    declared.remove(leaf)
    with pytest.raises(ValueError, match="undeclared build_inputs"):
        key()


def test_new_shadowing_header_changes_only_resolved_closure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RSINFER_BUILD_SM", "70")
    cache = tmp_path/"cache"

    def key(root: Path, *, shadow: bool, arch: str = "70") -> str:
        monkeypatch.setenv("RSINFER_BUILD_SM", arch)
        a, b = root/"first", root/"second"
        a.mkdir(parents=True, exist_ok=True)
        b.mkdir(exist_ok=True)
        main = root/"main.cpp"
        main.write_text("#include <x.h>\n")
        (b/"x.h").write_text("int shared;\n")
        if shadow:
            (a/"x.h").write_text("float shared;\n")
        args = ["c++", f"-I{a}", f"-I{b}"]
        return build.artifact_key(root, {main, *root.glob("*/*.h")}, [main], args, cache, lambda _: args)

    old = key(tmp_path/"old", shadow=False)
    assert key(tmp_path/"relocated", shadow=False) == old
    new = key(tmp_path/"relocated", shadow=True)
    assert new != old and key(tmp_path/"relocated", shadow=True, arch="75") != new
