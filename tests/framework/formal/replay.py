"""Scalar projections of freshly generated TLC safety and liveness traces."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from tests.framework.formal.run import cases

ROOT = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("FORMAL_RUNS", ROOT / ".runs"))


def controls(module: str, *, witnesses_only: bool = False) -> list[str]:
    return [c["name"] for c in cases() if c["module"] == module and c["expected"]
            and (not witnesses_only or c["name"].startswith("witness-"))]


def trace(module: str, case: str) -> list[dict[str, Any]]:
    folder = RUNS / case
    spec = next(c for c in cases() if c["name"] == case)
    result = json.loads((folder / "result.json").read_text())
    assert spec["module"] == module and result["outcome"] == "counterexample"
    assert all(result[k] == v for k, v in spec.items()), "regenerate traces after changing case definitions"
    data = (folder / "trace.json").read_bytes()
    assert result["model_sha256"] == hashlib.sha256((ROOT / "models" / f"{module}.tla").read_bytes()).hexdigest()
    assert result["trace_sha256"] == hashlib.sha256(data).hexdigest()
    parsed = json.loads(data)
    states = parsed["states"]
    if "loop_start" in parsed:
        states = states + states[parsed["loop_start"]:]  # replay one whole turn after the back edge
    return [s["values"] for s in states if s["values"]]
