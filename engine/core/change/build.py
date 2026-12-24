"""A unit's build step in a process of its own (change.md §4.6):
``python -m core.change.build <module>:<function> <seconds>``, started by the participant as the
leader of a session of its own (``Participant._run_builds``).

A SIGTERM from the participant or PR_SET_PDEATHSIG drains the compiler session before the
build lock is released. Ninja places its children in separate process groups.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import os
import signal
import sys
import time
from types import FrameType

_PR_SET_PDEATHSIG = 1
_PR_SET_CHILD_SUBREAPER = 36


def adopt_descendants() -> None:
    """Collect orphaned compiler children even in containers whose init never calls wait()."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")


def signal_session(sid: int, sig: int, *, leader: bool = True) -> int:
    """Send ``sig`` (0: nothing, only count) to every live process of session ``sid``
    (``/proc/<pid>/stat``), with or without its leader; how many."""
    sent = 0
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit() or (not leader and int(entry.name) == sid):
            continue
        try:
            with open(f"/proc/{entry.name}/stat", "rb") as f:
                fields = f.read().rsplit(b")", 1)[1].split()  # after "pid (comm)": state, ppid, pgrp, session
        except OSError:
            continue
        if int(fields[3]) != sid:
            continue
        pid = int(entry.name)
        if fields[0] == b"Z":
            if sig and leader and pid != sid:
                # waitpid can only reap our adopted children. Popen owns the session leader.
                with contextlib.suppress(ChildProcessError):
                    os.waitpid(pid, os.WNOHANG)
            continue
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, sig)
            sent += 1
    return sent


def run(entry: str, grace_s: float) -> None:
    sid = os.getsid(0)

    def stop(signum: int, frame: FrameType | None) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if sid == os.getpgid(0):
            # Drain compiler subprocesses while Python still owns the key. Let the outer
            # participant enforce the hard deadline, including time for Python's finally.
            deadline = time.monotonic() + grace_s / 3
            signal_session(sid, signal.SIGTERM, leader=False)
            while time.monotonic() < deadline and signal_session(sid, 0, leader=False):
                time.sleep(0.02)
            signal_session(sid, signal.SIGKILL, leader=False)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
    module, _, function = entry.partition(":")
    getattr(importlib.import_module(module), function)()
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
        raise RuntimeError(f"{entry} initialized CUDA during prepare")


if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]))
