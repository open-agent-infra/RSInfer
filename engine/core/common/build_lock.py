"""One advisory lock and one atomic publication per immutable build key."""

from __future__ import annotations

import fcntl
import shutil
import tempfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")


@contextmanager
def build_lock(directory: Path) -> Generator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    # Keep the inode. A waiter may already have it open when the builder dies.
    with (directory / ".rsinfer-build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (directory / "lock").unlink(missing_ok=True)
        for interrupted in directory.glob(".stage-*"):
            shutil.rmtree(interrupted)
        yield


def build_cached(directory: Path, filename: str, build: Callable[[Path], object], load: Callable[[Path], T]) -> T:
    """Publish before loading so all callers see the same stable library path."""
    with build_lock(directory):
        target = directory / filename
        if target.is_file():
            try:
                return load(target)
            except (ImportError, OSError):
                target.unlink()
        with tempfile.TemporaryDirectory(dir=directory, prefix=".stage-") as tmp:
            stage = Path(tmp)
            build(stage)
            (stage / filename).replace(target)
        return load(target)
