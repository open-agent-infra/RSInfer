"""Exercise collective failure on a real Gloo process group in the Linux suite."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.covers(edges=("ctrl", "state"), ladder=(2, 4, 5), kinds=("state", "framework"))
def test_group_recovery_and_control_liveness(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": str(repo / "engine"), "PYTHONUNBUFFERED": "1"}
    subprocess.run([sys.executable, "-P", str(Path(__file__).with_name("collective.py")), str(tmp_path)],
                   check=True, cwd=repo, env=env)
