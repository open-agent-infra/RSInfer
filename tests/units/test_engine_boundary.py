"""Bare-core boundary regression guards and model-agnostic extension contract tests.

Verifies that core ``engine/`` contains no concrete model names, reverse imports into model/kernel/
layer packages, or hardware accelerator library imports, and exercises the explicit extension
contracts (``CommitBackend``, ``SpecPlugin``, ``StateHolder`` sizing options, dynamic runtime
probing, and conditional deploy config emission).
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from core.common.ids import HostId, InstanceId, ProcId, UnitId
from core.contracts.columns import Column
from core.contracts.model import Assembly
from core.contracts.plan import (
    AsyncSpecBatch,
    Backend,
    BlockDrafter,
    CommitBackend,
    DevDraftBackend,
    DevSpecBackend,
    DraftChainBackend,
    GreedyVerifyModel,
    PlanKey,
    SpecCapabilities,
    SpecDecodeContext,
    SpecPlugin,
)
from core.contracts.records import AddedRow, BatchPlan, RowDelta, StateAssign, StateOps
from core.contracts.sampling import SamplingParams
from core.contracts.state import StateDecl
from core.contracts.tensor import Binding, Tensor
from core.plan.graph import DraftChainGraphPlan, DraftGraphPlan, VerifyGraphPlan, eager_verify_padding_step
from core.plan.unit import Plans, Unit as PlanUnit
from core.state.holder.unit import Holder
from deploy.pkg.env import TargetProfile, augment_profile_runtimes
from deploy.pkg.manifest import CompatSpec, PackageManifest
from deploy.pkg.registry_server import sample_install_target
from deploy.rsinfer import declared_config_keys, normalize_spec_algorithm
from executors.pytorch.spec import Speculative, spec_draft_tokens
from executors.pytorch.unit import PyTorchExecutor, Unit as ExecutorUnit
from platforms.base import StaleGraph
from platforms.torch_eager import TorchEagerPlatform
from unit.runtime.proxy import Provision, ServiceProxy
from worker.batch.unit import PersistentBatch as RealPersistentBatch

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "engine"

_FORBIDDEN_MODEL_RE = re.compile(
    r"\b(qwen38|qwen3_5|qwen3\.8|ds\s*1017|deepseek|dsv4|deepinfer|engram|dflash|dspark|ergo|glm53|step5|mimo)\b",
    re.IGNORECASE,
)
_FORBIDDEN_IMPORT_ROOTS = frozenset({
    "triton",
    "flashinfer",
    "tilelang",
    "deep_gemm",
    "flash_mla",
    "tile_kernels",
    "deep_select",
    "kernels",
    "models",
    "layers",
})
# Optional lazy-loaded Triton helper used only when req_to_token.is_cuda and find_spec("triton") is not None.
_OPTIONAL_TRITON_HELPERS = frozenset({
    Path("engine/worker/batch/page_assignment.py"),
})


def test_engine_contains_no_concrete_model_identifiers() -> None:
    """Core ``engine/`` Python code and unit manifests must stay free of concrete model names."""
    hits: list[str] = []
    for path in sorted(ENGINE.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".toml"):
            continue
        rel = path.relative_to(REPO)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            m = _FORBIDDEN_MODEL_RE.search(line)
            if m:
                hits.append(f"{rel}:{lineno}: {m.group(0)!r}")
    assert hits == [], f"model-specific identifier(s) leaked into core engine/: {hits}"

    plan_text = (ENGINE / "core" / "plan" / "unit.py").read_text(encoding="utf-8")
    assert '"layers.attn@1"' not in plan_text and '"layers.gdn@1"' not in plan_text

    exec_text = (ENGINE / "executors" / "pytorch" / "unit.py").read_text(encoding="utf-8")
    spec_text = (ENGINE / "executors" / "pytorch" / "spec.py").read_text(encoding="utf-8")
    assert '"gdn.slots"' not in exec_text and '"gdn.slots"' not in spec_text


def test_engine_has_no_reverse_package_or_accelerator_imports() -> None:
    """Core ``engine/`` must not import package modules (kernels/models/layers) or GPU DSLs."""
    assert not (ENGINE / "kernels").exists(), "engine/kernels/ must not exist in bare core"
    violations: list[str] = []
    for path in sorted(ENGINE.rglob("*.py")):
        rel = path.relative_to(REPO)
        forbidden = _FORBIDDEN_IMPORT_ROOTS - ({"triton"} if rel in _OPTIONAL_TRITON_HELPERS else set())
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in forbidden:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".", 1)[0]
                if root in forbidden:
                    violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                root = node.args[0].value.split(".", 1)[0]
                if root in forbidden:
                    violations.append(f"{rel}:{node.lineno}: import_module({node.args[0].value!r})")
    assert violations == [], f"forbidden reverse/accelerator import(s) in engine/: {violations}"
    # Optional Triton helpers must never be imported at top level by any engine module.
    batch_tree = ast.parse((ENGINE / "worker" / "batch" / "unit.py").read_text(encoding="utf-8"))
    for stmt in batch_tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module and "page_assignment" in stmt.module:
            raise AssertionError("worker/batch/unit.py must import page_assignment lazily, not at top level")


def test_frontend_http_model_default_is_model_agnostic() -> None:
    manifest = tomllib.loads((ENGINE / "frontend" / "http" / "unit.toml").read_text(encoding="utf-8"))
    assert manifest["config"]["frontend.model"]["default"] == "default"


class _DummyBinding:
    generation = 1

    def buffers(self) -> Mapping[str, Tensor]:
        return {}


class _PlainBackend:
    def __init__(self, name: str) -> None:
        self.name = name
        self.prepared = 0

    @property
    def binding(self) -> Binding:
        return _DummyBinding()

    def release_graphs(self) -> None:
        pass

    def resolve(self, states: Sequence[StateDecl]) -> Mapping[str, Mapping[str, str]]:
        return {"prefill": {"backend": "ref"}, "decode": {"backend": "ref"}, "graph": {"backend": "ref"}}

    def prepare(self, batch: Any, plan: BatchPlan, key: PlanKey) -> None:
        self.prepared += 1


class _RecurrentBackend(_PlainBackend):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.commits = 0

    def commit(self, steps: Tensor, track_steps: Tensor) -> None:
        self.commits += 1


class _FakeBatch:
    def __init__(self) -> None:
        self.paged_registered: list[str] = []
        self.spec_prepared: list[tuple[int, int, str]] = []
        self.rows: dict[int, Any] = {}
        self._tensors = {"last_token": torch.zeros(4, dtype=torch.int64)}

    @property
    def binding(self) -> Any:
        return type("B", (), {"generation": 1, "buffers": lambda _s: self._tensors})()

    def register_paged(self, kind: str) -> None:
        self.paged_registered.append(kind)

    def prepare_spec(self, draft_tokens: int, hidden_size: int, dtype: str) -> None:
        self.spec_prepared.append((draft_tokens, hidden_size, dtype))

    def check(self, delta: RowDelta, plan: BatchPlan) -> str:
        return ""

    def apply(self, delta: RowDelta, state: StateOps) -> None:
        pass

    def ids(self, kind: str) -> Mapping[int, Sequence[int]]:
        return {}

    def track(self, kind: str) -> tuple[list[int], list[int], list[int]]:
        return ([0], [1], [-32]) if kind == "ssm.slots" else ([], [], [])


class _FakeCatalog:
    version = 1

    def sources(self) -> list[str]:
        return []


class _FakePlatform:
    def info(self) -> Any:
        return type("Info", (), {"name": "fake"})()

    def devices(self) -> list[Any]:
        return [type("Dev", (), {"capabilities": ("cpu",)})()]

    def synchronize(self, device: int) -> None:
        pass


class _FakeCtx:
    def __init__(self, services: Mapping[str, Any]) -> None:
        self.platform = _FakePlatform()
        self.services = dict(services)
        self.provided: dict[str, Any] = {}
        self.config_cbs: dict[str, Callable[[Any], None]] = {}

    def use(self, name: str) -> Any:
        return self.services[name]

    def get(self, name: str) -> Any:
        return self.services.get(name)

    def effect(self, fn: Callable[[], Any], *, label: str = "") -> None:
        pass

    def derived(self, name: str, *, rebuild: str = "", units: Sequence[str] = ()) -> None:
        pass

    def on_config(self, key: str, fn: Callable[[Any], None]) -> None:
        self.config_cbs[key] = fn

    def provide(self, name: str, obj: Any) -> None:
        self.provided[name] = obj


def _proxy(name: str, obj: Any) -> ServiceProxy:
    owner = InstanceId(ProcId(HostId("h"), "worker", 0), UnitId("test.unit"), 1)
    return ServiceProxy(Provision(name, owner, obj))


def test_plan_discovers_commit_and_draft_backends_by_capability() -> None:
    """``core.plan`` classifies ``CommitBackend`` and draft backends without hardcoded service names."""
    attn = _PlainBackend("custom_attn")
    ssm = _RecurrentBackend("custom_ssm")
    assert isinstance(ssm, CommitBackend) and not isinstance(attn, CommitBackend)

    attn_proxy = _proxy("layers.custom_attn@1", attn)
    ssm_proxy = _proxy("layers.custom_ssm@1", ssm)
    states = [
        StateDecl("kv.custom", 0, {"k": ((16, 1, 8), "bf16")}, "request", tokens_per_item=16),
        StateDecl("ssm.slots", 1, {"s": ((8, 8), "f32")}, "slot"),
    ]
    model = type(
        "FakeModel",
        (),
        {
            "assembly": Assembly(["layers.custom_attn@1", "layers.custom_ssm@1"], states, []),
            "backends": {"layers.custom_attn@1": attn_proxy, "layers.custom_ssm@1": ssm_proxy},
            "stores": {"kv.custom": object(), "ssm.slots": object()},
        },
    )()
    batch = _FakeBatch()
    ctx = _FakeCtx({
        "model@1": _proxy("model@1", model),
        "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
        "worker.batch@1": _proxy("worker.batch@1", batch),
        "state.weights@1": _proxy("state.weights@1", object()),
    })
    cfg = {
        "plan.cuda_graph": "off",
        "plan.graph_memory_bytes": 1 << 20,
        "plan.graph_buckets": [],
        "plan.draft_chain_graph": False,
        "batch.max_rows": 8,
        "holder.sleep": False,
    }
    unit = PlanUnit(ctx, cfg)
    assert batch.paged_registered == ["kv.custom"]
    assert unit.plans.draft_backends == [attn_proxy]
    assert unit.plans.commit_backends == [ssm_proxy]
    unit.plans.commit(torch.zeros(1), torch.zeros(1))
    assert ssm.commits == 1


class _DummySpecPlugin:
    algorithm = "block_spec"
    capabilities = SpecCapabilities(skip_standard_draft_graphs=True, owns_draft_tokens=True)

    def __init__(self) -> None:
        self.settled = 0
        self.decode_tracks: list[tuple[list[int], list[int], list[int]]] = []
        self.prefilled = 0
        self.closed = 0

    def validate_spec_config(self, config: Any) -> int:
        return 4 if config["spec.algorithm"] == "block_spec" else 0

    def prepare_graphs(self, sizes: Sequence[int], steps: int, device: Any, batch: Any,
                       backends: Sequence[Backend], verify_graphs: Mapping[int, Any], catalog: Any) -> None:
        pass

    def capture_bucket(self, size: int, batch: Any, model: Any, stores: Sequence[Any], recorder: Any) -> None:
        pass

    def graph_summary(self) -> Mapping[str, Any]:
        return {"plugin_graphs": True}

    def close_graphs(self) -> None:
        self.closed += 1

    def settle(self) -> None:
        self.settled += 1

    def prefill(self, plan: BatchPlan, rows: list[int], num_tokens: list[int], positions: list[int],
                input_ids: Tensor, pos: Tensor, last_index: Tensor) -> tuple[Tensor, Tensor]:
        self.prefilled += 1
        return torch.tensor([7], dtype=torch.int64), torch.zeros((1, 8))

    def step_decode(self, ctx: SpecDecodeContext) -> tuple[Tensor, Tensor, Any]:
        self.decode_tracks.append(ctx.state_track)
        done = type("Done", (), {"lengths": torch.tensor([2], dtype=torch.int64)})()
        return torch.tensor([[11, 12, 0, 0]], dtype=torch.int64), torch.tensor([2]), done


def test_spec_plugin_fail_fast_and_delegation() -> None:
    """Malformed ``model.spec_plugin`` fails fast; valid plugins handle custom algorithms end-to-end."""
    bad_model = type("BadModel", (), {"spec_plugin": object()})()
    base_cfg = {"spec.algorithm": "block_spec", "spec.num_steps": 3, "spec.eagle_topk": 1, "spec.num_draft_tokens": 4}
    with pytest.raises(TypeError, match="SpecPlugin"):
        spec_draft_tokens(base_cfg, bad_model)

    # Also verify core.plan fails fast on malformed model.spec_plugin.
    states = [StateDecl("kv.paged", 0, {"k": ((16, 1, 8), "bf16")}, "request", tokens_per_item=16)]
    bad_plan_model = type(
        "BadPlanModel",
        (),
        {"assembly": Assembly([], states, []), "backends": {}, "stores": {}, "spec_plugin": object()},
    )()
    ctx = _FakeCtx({
        "model@1": _proxy("model@1", bad_plan_model),
        "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
        "worker.batch@1": _proxy("worker.batch@1", _FakeBatch()),
        "state.weights@1": _proxy("state.weights@1", object()),
    })
    plan_cfg = {
        "plan.cuda_graph": "off",
        "plan.graph_memory_bytes": 1 << 20,
        "plan.graph_buckets": [],
        "plan.draft_chain_graph": False,
        "batch.max_rows": 8,
        "holder.sleep": False,
    }
    with pytest.raises(TypeError, match="SpecPlugin"):
        PlanUnit(ctx, plan_cfg)

    # Inconsistent capabilities (owns_draft_tokens without skip_standard_draft_graphs) fail fast.
    bad_caps_plugin = _DummySpecPlugin()
    bad_caps_plugin.capabilities = SpecCapabilities(skip_standard_draft_graphs=False, owns_draft_tokens=True)
    bad_caps_model = type(
        "BadCapsModel",
        (),
        {"assembly": Assembly([], states, []), "backends": {}, "stores": {}, "spec_plugin": bad_caps_plugin,
         "draft_tokens": 4, "hidden_size": 8, "dtype": "bf16"},
    )()
    with pytest.raises(ValueError, match="skip_standard_draft_graphs"):
        PlanUnit(_FakeCtx({
            "model@1": _proxy("model@1", bad_caps_model),
            "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
            "worker.batch@1": _proxy("worker.batch@1", _FakeBatch()),
            "state.weights@1": _proxy("state.weights@1", object()),
        }), plan_cfg)

    # When draft_tokens == 0, spec_plugin is not attached to Plans and Plans.close() stays a no-op.
    inactive_plugin = _DummySpecPlugin()
    inactive_model = type(
        "InactivePluginModel",
        (),
        {"assembly": Assembly([], states, []), "backends": {}, "stores": {}, "spec_plugin": inactive_plugin,
         "draft_tokens": 0},
    )()
    inactive_unit = PlanUnit(_FakeCtx({
        "model@1": _proxy("model@1", inactive_model),
        "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
        "worker.batch@1": _proxy("worker.batch@1", _FakeBatch()),
        "state.weights@1": _proxy("state.weights@1", object()),
    }), plan_cfg)
    assert inactive_unit.plans.spec_plugin is None
    inactive_unit.plans.close()
    assert inactive_plugin.closed == 0

    # Valid SpecPlugin delegates config validation and step execution cleanly.
    plugin = _DummySpecPlugin()
    assert isinstance(plugin, SpecPlugin)
    good_model = type("GoodModel", (), {"spec_plugin": plugin})()
    assert spec_draft_tokens(base_cfg, good_model) == 4

    batch = _FakeBatch()
    plans = type("Plans", (), {"get": lambda _s, _k: object(), "required": False, "buckets": lambda _s, _p: []})()
    exe = PyTorchExecutor(
        _FakePlatform(), batch, cast(Any, plans), object(), {},
        spec_plugin=plugin, spec_track_kinds=("ssm.slots",),
    )
    decode_plan = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [5]),
        Column.of("i64", [42]), Column.of("u8", [0]), "decode", 0, 4,
    )
    step = exe.submit(1, RowDelta(), decode_plan, StateOps())
    assert not hasattr(step, "reason")
    sampled = step.finish()  # type: ignore[union-attr]
    assert list(sampled.counts.values()) == [2]
    assert list(sampled.tokens.values()) == [11, 12]
    assert plugin.settled == 1
    assert plugin.decode_tracks == [([0], [1], [-32])]


class _DummyBlockDrafter:
    def __init__(self) -> None:
        self.prefill_calls = 0
        self.step_calls = 0
        self.reset_calls: list[set[int] | None] = []

    def validate_spec_config(self, config: Any) -> int:
        return int(config["spec.num_draft_tokens"]) if config["spec.algorithm"] == "block_draft" else 0

    def supports_async_draft(self, batch_size: int) -> bool:
        return batch_size <= 4

    def prefill_draft(
        self,
        rows: Sequence[int],
        starts: Sequence[int],
        counts: Sequence[int],
        sampled: Tensor,
        target_hidden: Tensor,
        *,
        sample_at: Sequence[int] | None = None,
    ) -> Tensor:
        self.prefill_calls += 1
        n = len(rows) if sample_at is None else len(sample_at)
        return torch.full((n, 3), 5, dtype=torch.int64, device=sampled.device)

    def step_draft(
        self,
        idx: Tensor,
        starts: Tensor,
        accepts: Tensor,
        last_tokens: Tensor,
        target_hidden: Tensor,
    ) -> Tensor:
        self.step_calls += 1
        return torch.full((idx.shape[0], 3), 6, dtype=torch.int64, device=idx.device)

    def reset_rows(self, rows: set[int] | None = None) -> None:
        self.reset_calls.append(None if rows is None else set(rows))


class _AsyncBatchStub:
    def __init__(self) -> None:
        self.max_rows = 4
        self.max_context_len = 64
        self.page_size = 16
        self.paged_kinds = {"kv.custom"}
        self.rebuilt = False
        self.rows: dict[int, Any] = {
            0: type(
                "Row",
                (),
                {
                    "sampling": SamplingParams(temperature=0.0),
                    "ids": {"kv.custom": [0, 1, 2, 3]},
                    "has_previous": True,
                    "committed": 4,
                    "has_drafts": True,
                },
            )()
        }
        self._tensors: dict[str, torch.Tensor] = {
            "last_token": torch.zeros(5, dtype=torch.int64),
            "req_to_token": torch.zeros((5, 64), dtype=torch.int32),
        }

    @property
    def binding(self) -> Any:
        return type("B", (), {"generation": 1, "buffers": lambda _s: self._tensors})()

    def prepare_spec(self, draft_tokens: int, hidden_size: int, dtype: str) -> None:
        self._tensors["spec.drafts"] = torch.zeros((5, draft_tokens - 1), dtype=torch.int64)
        self._tensors["spec.hidden"] = torch.zeros((5, hidden_size), dtype=torch.float32)

    def sampling(self, rows: Sequence[int]) -> list[SamplingParams]:
        return [self.rows[r].sampling for r in rows]

    def committed(self, row: int) -> int | None:
        return self.rows[row].committed

    def has_drafts(self, row: int) -> bool:
        return bool(self.rows[row].has_drafts)

    def has_row(self, row: int) -> bool:
        return row in self.rows

    def mark_previous(self, rows: Sequence[int]) -> None:
        for r in rows:
            self.rows[r].has_previous = True

    def can_advance_spec(
        self,
        delta: RowDelta,
        plan: BatchPlan,
        state: StateOps | None,
        draft_tokens: int,
        pending_ub: Mapping[int, int],
        pending_drafts: AbstractSet[int],
        dev_seeded: AbstractSet[int],
    ) -> bool:
        return RealPersistentBatch.can_advance_spec(
            cast(Any, self), delta, plan, state, draft_tokens, pending_ub, pending_drafts, dev_seeded
        )

    def record(self, rows: Sequence[int], tokens: Tensor) -> None:
        for r, tok in zip(rows, tokens.tolist(), strict=True):
            self._tensors["last_token"][r + 1] = int(tok)
            self.rows[r].has_previous = True

    def record_dev(self, rows: Sequence[int], idx: Tensor, tokens: Tensor) -> None:
        self._tensors["last_token"][idx] = tokens.to(torch.int64)
        self.mark_previous(rows)

    def speculated(self, rows: Sequence[int], committed: Sequence[int]) -> None:
        for r, at in zip(rows, committed, strict=True):
            self.rows[r].committed = at
            self.rows[r].has_drafts = True


class _DevSpecBackendStub(_PlainBackend):
    def can_prepare_spec_dev(self, v_bucket: int, steps: int, d_bucket: int) -> bool:
        return v_bucket >= 1 and steps == 4

    def prepare_verify_graph_dev(self, batch: Any, size: int, steps: int, rids: Sequence[int],
                                 idx_dev: Tensor, start_dev: Tensor, start_lb: Sequence[int]) -> bool:
        return True


class _GreedyVerifyModelStub:
    def forward_verify_greedy_and_hidden(
        self, input_ids: Tensor, positions: Tensor, last_index: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        n = input_ids.shape[0]
        return torch.full((n,), 5, dtype=torch.int64), torch.zeros((n, 8)), torch.zeros((n, 8))

    def logits_from_hidden(self, hidden: Tensor) -> Tensor:
        return torch.zeros((hidden.shape[0], 16))


class _DevPlansStub:
    required = False

    def __init__(self, drafter: BlockDrafter) -> None:
        self.drafter = drafter
        self.supports_greedy_verify = True
        self.replayed_greedy = False
        self.has_replayed_extend = False
        self.verify_dev_calls = 0
        self.verify_dev_log: list[tuple[list[int], list[int], list[int]]] = []
        self.verify_fallback_starts: list[list[int]] = []
        self.commits = 0

    def get(self, key: PlanKey) -> Any:
        return object()

    def buckets(self, phase: str) -> list[int]:
        return []

    def supports_dev_spec(self, n: int, steps: int, *, sync_bucket: int = 0) -> bool:
        return self.drafter.supports_async_draft(n)

    def draft_chain_dev(self, batch: Any, n: int, idx_dev: Tensor, start_dev: Tensor, *, sync_bucket: int = 0) -> None:
        return None

    def draft_decode_dev(self, batch: Any, n: int, idx_dev: Tensor, input_ids: Tensor, positions: Tensor,
                         hidden: Tensor, *, sync_bucket: int = 0) -> None:
        return None

    def draft_extend_fast(self, n: int, input_ids: Tensor, last_index: Tensor) -> None:
        return None

    def prefill_hidden(self, batch: Any, plan: BatchPlan, input_ids: Tensor, positions: Tensor,
                       last_index: Tensor) -> tuple[Tensor, Tensor]:
        return torch.zeros((last_index.shape[0], 16)), torch.zeros((input_ids.shape[0], 8))

    def verify_dev(self, batch: Any, rids: Sequence[int], idx_dev: Tensor, start_dev: Tensor,
                   start_lb: Sequence[int], input_ids: Tensor, positions: Tensor,
                   *, sync_bucket: int = 0, greedy: bool = False) -> tuple[Tensor, Tensor] | None:
        self.verify_dev_calls += 1
        self.verify_dev_log.append((start_dev.tolist(), positions.tolist(), list(start_lb)))
        self.replayed_greedy = greedy
        n = len(rids) * 4
        if greedy:
            # Draft tokens are [5, 5, 5]; return [5, 5, 6, 7] -> accepts 3 tokens (bonus + 2 matches).
            return torch.tensor([5, 5, 6, 7] * len(rids), dtype=torch.int64), torch.zeros((n, 8))
        return torch.zeros((n, 16)), torch.zeros((n, 8))

    def verify(self, batch: Any, view: BatchPlan, input_ids: Tensor, positions: Tensor,
               *, sync_bucket: int = 0, greedy: bool = False) -> tuple[Tensor, Tensor]:
        self.verify_fallback_starts.append([int(x) for x in view.positions.values()])
        rids = [int(r) for r in view.rows.values()]
        res = _DevPlansStub.verify_dev(self, batch, rids, torch.ones(len(rids), dtype=torch.int64),
                                       torch.zeros(len(rids), dtype=torch.int64), [0] * len(rids),
                                       input_ids, positions, sync_bucket=sync_bucket, greedy=greedy)
        assert res is not None
        return res

    def commit(self, steps: Tensor, track_steps: Tensor, *, after_event: Any = None) -> None:
        self.commits += 1


class _SamplerStub:
    force_topk = 0

    def sample(self, logits: Tensor, params: Sequence[SamplingParams], positions: Any) -> Tensor:
        return torch.full((logits.shape[0],), 9, dtype=torch.int64)

    def accept(self, logits: Tensor, drafts: Tensor, params: Sequence[SamplingParams],
               starts: Tensor) -> tuple[Tensor, Tensor]:
        return torch.zeros((drafts.shape[0], drafts.shape[1] + 1), dtype=torch.int64), torch.ones(drafts.shape[0], dtype=torch.int64)


def test_block_drafter_greedy_verify_and_async_overlap() -> None:
    """``BlockDrafter``, ``GreedyVerifyModel``, ``DevSpecBackend``, and 2-step async overlap work cleanly."""
    assert isinstance(_DummyBlockDrafter(), BlockDrafter)
    assert isinstance(_GreedyVerifyModelStub(), GreedyVerifyModel)
    assert isinstance(_DevSpecBackendStub("dev"), DevSpecBackend)

    cfg = {"spec.algorithm": "block_draft", "spec.num_steps": 3, "spec.eagle_topk": 1, "spec.num_draft_tokens": 4}
    with pytest.raises(TypeError, match="BlockDrafter"):
        spec_draft_tokens(cfg, type("Bad", (), {"block_drafter": object()})())

    drafter = _DummyBlockDrafter()
    assert spec_draft_tokens(cfg, type("Good", (), {"block_drafter": drafter})()) == 4

    # PlanUnit rejects malformed block_drafter and activates valid block_drafter when draft_tokens > 0.
    states = [StateDecl("kv.custom", 0, {"k": ((16, 1, 8), "bf16")}, "request", tokens_per_item=16)]
    plan_cfg = {
        "plan.cuda_graph": "off",
        "plan.graph_memory_bytes": 1 << 20,
        "plan.graph_buckets": [],
        "plan.draft_chain_graph": False,
        "batch.max_rows": 8,
        "holder.sleep": False,
    }
    bad_model = type("BadPlan", (), {"assembly": Assembly([], states, []), "backends": {}, "stores": {}, "block_drafter": object()})()
    with pytest.raises(TypeError, match="BlockDrafter"):
        PlanUnit(_FakeCtx({
            "model@1": _proxy("model@1", bad_model),
            "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
            "worker.batch@1": _proxy("worker.batch@1", _FakeBatch()),
            "state.weights@1": _proxy("state.weights@1", object()),
        }), plan_cfg)

    good_plan_model = type(
        "GoodPlan",
        (),
        {"assembly": Assembly([], states, []), "backends": {}, "stores": {}, "block_drafter": drafter,
         "draft_tokens": 4, "hidden_size": 8, "dtype": "bf16"},
    )()
    unit = PlanUnit(_FakeCtx({
        "model@1": _proxy("model@1", good_plan_model),
        "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
        "worker.batch@1": _proxy("worker.batch@1", _FakeBatch()),
        "state.weights@1": _proxy("state.weights@1", object()),
    }), plan_cfg)
    assert isinstance(unit.plans, Plans) and unit.plans.block_drafter is drafter

    # Exercise prefill + two consecutive decode steps with 2-step async overlap enabled.
    batch = _AsyncBatchStub()
    plans = _DevPlansStub(drafter)
    spec = Speculative(plans, batch, _SamplerStub(), 4, 8, "f32", async_overlap=True, drafter=drafter)
    prefill_plan = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [4]), Column.of("i32", [0]),
        Column.of("i64", [1, 2, 3, 4]), Column.of("u8", [0]), "prefill", 0, 4,
    )
    spec.prefill(prefill_plan, [0], [4], [0], torch.tensor([1, 2, 3, 4]), torch.arange(4), torch.tensor([3]))
    assert drafter.prefill_calls == 1
    assert batch._tensors["spec.drafts"][1].tolist() == [5, 5, 5]

    dec_plan = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [4]),
        Column.of("i64", []), Column.of("u8", [1]), "decode", 0, 4,
    )
    # Step 1 (greedy verify accepts 3 tokens: committed_dev[1] advances 4 -> 7).
    toks1, acc1, _ = spec.decode(dec_plan, [0], [4], torch.tensor([9]), ([], [], []), async_step=False)
    assert acc1.tolist() == [3] and toks1[0, :3].tolist() == [5, 5, 6]
    assert drafter.step_calls == 1 and plans.commits == 1
    assert batch._tensors["spec.drafts"][1].tolist() == [6, 6, 6]

    # Step 2 qualifies for async overlap without calling settle() (mock pending event stays un-queried).
    spec._pending[0].event = type("PendingEv", (), {"query": lambda _s: False, "synchronize": lambda _s: None})()
    assert spec.can_async_decode(RowDelta(), dec_plan, torch.device("cpu"), StateOps())
    spec.supersede(RowDelta(), dec_plan, is_async_decode=True)
    _, acc2, _ = spec.decode(dec_plan, [0], [4], torch.tensor([6]), ([], [], []), async_step=True)
    assert acc2.tolist() == [1]  # drafts [6,6,6] vs pred [5,5,6,7] -> 1 token accepted
    assert plans.verify_dev_calls == 2
    assert plans.verify_dev_log[1] == ([7], [7, 8, 9, 10], [5])
    spec.settle()
    assert batch.committed(0) == 8  # 4 + 3 + 1

    # Row removal notifies BlockDrafter.reset_rows.
    spec.supersede(RowDelta(removed=Column.of("i32", [0])), dec_plan)
    spec.supersede(RowDelta(full=True), dec_plan)
    assert drafter.reset_calls == [{0}, None]


def test_async_overlap_regression_guards_and_draft_chain_prefill_continuations() -> None:
    """Regression coverage for greedy ~own clamping, continuous overlap bound re-anchoring,
    supersede consistency, DevDraftBackend gating, plugin/drafter mutual exclusion,
    DraftChainGraphPlan._forward_chain, and prefill continuation chunks."""
    # I2: Consistent rejection when a model exposes both spec_plugin and block_drafter.
    cfg = {"spec.algorithm": "", "spec.num_steps": 3, "spec.eagle_topk": 1, "spec.num_draft_tokens": 4}
    both = type("Both", (), {"spec_plugin": _DummySpecPlugin(), "block_drafter": _DummyBlockDrafter()})()
    with pytest.raises(ValueError, match="both spec_plugin and block_drafter"):
        spec_draft_tokens(cfg, both)

    # C1: Even if a custom PlanService sets replayed_greedy=True on a batch with a non-own row
    # whose spec.drafts contains stale garbage matching target predictions, drafts are zeroed and
    # accept is clamped to 1.
    drafter = _DummyBlockDrafter()
    batch = _AsyncBatchStub()

    class _AlwaysGreedyPlans(_DevPlansStub):
        def verify_dev(self, batch: Any, rids: Sequence[int], idx_dev: Tensor, start_dev: Tensor,
                       start_lb: Sequence[int], input_ids: Tensor, positions: Tensor,
                       *, sync_bucket: int = 0, greedy: bool = False) -> tuple[Tensor, Tensor]:
            assert input_ids[1:].tolist() == [0, 0, 0]  # non-own draft tokens defensively zeroed
            self.replayed_greedy = True
            return torch.tensor([0, 0, 0, 0] * len(rids), dtype=torch.int64), torch.zeros((len(rids) * 4, 8))

    greedy_plans = _AlwaysGreedyPlans(drafter)
    spec_c1 = Speculative(greedy_plans, batch, _SamplerStub(), 4, 8, "f32", async_overlap=True, drafter=drafter)
    batch._tensors["spec.drafts"][1] = torch.tensor([999999, 5, 5], dtype=torch.int64)
    batch.rows[0].has_drafts = False
    dec_plan = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [4]),
        Column.of("i64", []), Column.of("u8", [0]), "decode", 0, 4,
    )
    _, acc_c1, _ = spec_c1.decode(dec_plan, [0], [4], torch.tensor([9]), ([], [], []), async_step=False)
    assert acc_c1.tolist() == [1]

    # C2: Sustained 12-step async overlap where _pending never empties keeps _row_lb / _row_ub
    # tightly anchored to batch.committed(0) rather than drifting linearly.
    batch2 = _AsyncBatchStub()
    plans2 = _DevPlansStub(drafter)
    spec2 = Speculative(plans2, batch2, _SamplerStub(), 4, 8, "f32", async_overlap=True, drafter=drafter)
    prefill_plan = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [4]), Column.of("i32", [0]),
        Column.of("i64", [1, 2, 3, 4]), Column.of("u8", [0]), "prefill", 0, 4,
    )
    spec2.prefill(prefill_plan, [0], [4], [0], torch.tensor([1, 2, 3, 4]), torch.arange(4), torch.tensor([3]))
    dec_prev = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [4]),
        Column.of("i64", []), Column.of("u8", [1]), "decode", 0, 4,
    )

    class _ToggleEv:
        def __init__(self, ready: bool = False) -> None:
            self.ready = ready

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.ready = True

    spec2.decode(dec_prev, [0], [4], torch.tensor([9]), ([], [], []), async_step=False)
    ev_prev = _ToggleEv(False)
    spec2._pending[-1].event = ev_prev
    for step_idx in range(12):
        # Step k launches while step k-1 is still unsettled; after step 1, mark step k-2 ready so
        # settle_ready() pops 1 entry while leaving 1 entry in _pending (so _pending never empties!).
        assert spec2.can_async_decode(RowDelta(), dec_prev, torch.device("cpu"), StateOps())
        spec2.supersede(RowDelta(), dec_prev, is_async_decode=True)
        spec2.decode(dec_prev, [0], [4], torch.tensor([6]), ([], [], []), async_step=True)
        ev_cur = _ToggleEv(False)
        spec2._pending[-1].event = ev_cur
        ev_prev.ready = True
        ev_prev = ev_cur
        if step_idx >= 1:
            assert len(spec2._pending) == 2
            spec2.settle_ready()
            assert len(spec2._pending) == 1
            committed = batch2.committed(0)
            assert committed is not None
            # Tight bounds for 1 unsettled step: lb == committed + 1, ub == committed + D.
            assert spec2._row_lb[0] == committed + 1
            assert spec2._row_ub[0] == committed + 4

    # C3: A prev=False row without settled batch.has_drafts is rejected by can_async_decode so
    # supersede(is_async_decode=True) cannot disagree with decode()'s own flag.
    batch2.rows[0].has_drafts = False
    dec_no_prev = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [4]),
        Column.of("i64", [6]), Column.of("u8", [0]), "decode", 0, 4,
    )
    assert not spec2.can_async_decode(RowDelta(), dec_no_prev, torch.device("cpu"), StateOps())
    spec2.settle()

    # I1: Plans.supports_dev_spec requires DevDraftBackend on draft_backends when draft_graphs is used.
    dev_verify_backend = _DevSpecBackendStub("verify")
    assert not isinstance(dev_verify_backend, DevDraftBackend)
    chain_plans = Plans(object(), [dev_verify_backend], draft_backends=[dev_verify_backend])
    chain_plans.deps = type("Deps", (), {"valid": lambda _s: True})()  # type: ignore[assignment]
    v_plan = VerifyGraphPlan(2, 4, torch.device("cpu"), [dev_verify_backend])
    v_plan.extend = object()  # type: ignore[assignment]
    chain_plans.verify_graphs[2] = v_plan
    chain_plans.draft_graphs[2] = DraftGraphPlan(2, 8, torch.float32, torch.device("cpu"), [dev_verify_backend])
    assert not chain_plans.supports_dev_spec(1, 4)

    # I3 / DraftChainGraphPlan._forward_chain with int32 row_indices.
    class _LayoutStub:
        def __init__(self) -> None:
            self.row_indices = torch.tensor([1, 0], dtype=torch.int32)
            self.out_loc = torch.zeros(2, dtype=torch.int64)
            self.token_seq_lens = torch.zeros(2, dtype=torch.int32)

    class _DraftChainBackendStub(_DevSpecBackendStub):
        def __init__(self) -> None:
            super().__init__("draft_chain")
            self.layout = _LayoutStub()

        def supports_draft_chain_dev(self, device: Any) -> bool:
            return True

        def draft_graph_layout(self, size: int) -> _LayoutStub | None:
            return self.layout if size == 2 else None

        def prepare_draft_chain_dev(self, batch: Any, size: int, idx_dev: Tensor) -> bool:
            return True

    dc_backend = _DraftChainBackendStub()
    assert isinstance(dc_backend, DraftChainBackend)
    dc_batch = _AsyncBatchStub()
    dc_batch.prepare_spec(4, 8, "f32")
    dc_batch._tensors["req_to_token"][1, 4] = 40
    dc_batch._tensors["req_to_token"][1, 5] = 41
    dc_batch._tensors["spec.drafts"][1, 0] = 3
    dc_model = type("ChainModel", (), {
        "draft_forward": lambda _s, tok, pos, hid, idx: (
            torch.eye(16)[(tok + 1) % 16], hid,
        ),
    })()
    dc_graph = DraftChainGraphPlan(2, 4, torch.device("cpu"), [dc_backend])
    dc_graph.starts.copy_(torch.tensor([4, 0], dtype=torch.int64))
    step0_logits = dc_graph._forward_chain(cast(Any, dc_batch), dc_model)
    assert step0_logits.shape == (2, 16)
    assert dc_graph.out_drafts[0].tolist() == [3, 4, 5]
    assert dc_backend.layout.out_loc[0].item() == 41
    assert dc_backend.layout.token_seq_lens[0].item() == 6

    # I5: Speculative.prefill with empty sample_at=[] and partial sample_at=[1] for BlockDrafter.
    batch_cont = _AsyncBatchStub()
    batch_cont.rows[0].committed = None
    batch_cont.rows[0].has_drafts = False
    batch_cont.rows[1] = type(
        "Row",
        (),
        {
            "sampling": SamplingParams(temperature=0.0),
            "has_drafts": False,
            "has_previous": False,
            "committed": None,
            "ids": {"kv.custom": [2, 3]},
        },
    )()
    drafter_cont = _DummyBlockDrafter()
    spec_cont = Speculative(_DevPlansStub(drafter_cont), batch_cont, _SamplerStub(), 4, 8, "f32", drafter=drafter_cont)
    cont_plan = BatchPlan(
        Column.of("i32", [0, 1]), Column.of("i32", [2, 2]), Column.of("i32", [0, 0]),
        Column.of("i64", [1, 2, 3, 4]), Column.of("u8", [0, 0]), "prefill", 0, 4,
        Column.of("i64", [99, 100]),
    )
    sampled_empty, _ = spec_cont.prefill(
        cont_plan, [0, 1], [2, 2], [0, 0], torch.tensor([1, 2, 3, 4]), torch.tensor([0, 1, 0, 1]),
        torch.empty(0, dtype=torch.int64), sample_at=[], row_ends=torch.tensor([1, 3]),
    )
    assert sampled_empty.numel() == 0 and drafter_cont.prefill_calls == 1
    assert batch_cont.committed(0) is None and batch_cont.committed(1) is None

    part_plan = BatchPlan(
        Column.of("i32", [0, 1]), Column.of("i32", [2, 2]), Column.of("i32", [0, 0]),
        Column.of("i64", [1, 2, 3, 4]), Column.of("u8", [0, 0]), "prefill", 0, 4,
        Column.of("i64", [99, -1]),
    )
    sampled_part, _ = spec_cont.prefill(
        part_plan, [0, 1], [2, 2], [0, 0], torch.tensor([1, 2, 3, 4]), torch.tensor([0, 1, 0, 1]),
        torch.tensor([3]), sample_at=[1], row_ends=torch.tensor([1, 3]),
    )
    assert sampled_part.tolist() == [9] and batch_cont.committed(0) is None and batch_cont.committed(1) == 2


def test_async_overlap_fallback_stale_graph_bounds_and_executor_lifecycle() -> None:
    """Covers TP-safe async_step fallback, StaleGraph handling, draft-only backend tracking,
    GreedyVerifyModel inference-mode + warmup, PersistentBatch bounds, mixed batches,
    chain-drafter prefill continuations, and PyTorchExecutor submit/synchronize/live config."""
    # 1. CRITICAL #1: Runtime None from verify_dev / draft_extend_fast under async_step=True
    # cleanly settles prior steps and refreshes host starts instead of raising or passing stale starts.
    drafter = _DummyBlockDrafter()
    batch = _AsyncBatchStub()

    class _FallbackVerifyPlans(_DevPlansStub):
        def __init__(self, d: BlockDrafter) -> None:
            super().__init__(d)
            self.fail_dev = False

        def verify_dev(self, batch: Any, rids: Sequence[int], idx_dev: Tensor, start_dev: Tensor,
                       start_lb: Sequence[int], input_ids: Tensor, positions: Tensor,
                       *, sync_bucket: int = 0, greedy: bool = False) -> tuple[Tensor, Tensor] | None:
            if self.fail_dev:
                return None
            return super().verify_dev(batch, rids, idx_dev, start_dev, start_lb, input_ids, positions,
                                      sync_bucket=sync_bucket, greedy=greedy)

    fb_plans = _FallbackVerifyPlans(drafter)
    spec_fb = Speculative(fb_plans, batch, _SamplerStub(), 4, 8, "f32", async_overlap=True, drafter=drafter)
    prefill_plan = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [4]), Column.of("i32", [0]),
        Column.of("i64", [1, 2, 3, 4]), Column.of("u8", [0]), "prefill", 0, 4,
    )
    spec_fb.prefill(prefill_plan, [0], [4], [0], torch.tensor([1, 2, 3, 4]), torch.arange(4), torch.tensor([3]))
    dec_plan = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [4]),
        Column.of("i64", []), Column.of("u8", [1]), "decode", 0, 4,
    )
    spec_fb.decode(dec_plan, [0], [4], torch.tensor([9]), ([], [], []), async_step=False)
    spec_fb._pending[0].event = type("PendingEv", (), {"query": lambda _s: False, "synchronize": lambda _s: None})()
    fb_plans.fail_dev = True
    spec_fb.supersede(RowDelta(), dec_plan, is_async_decode=True)
    _, acc_fb, done_fb = spec_fb.decode(dec_plan, [0], [4], torch.tensor([6]), ([], [], []), async_step=True)
    assert acc_fb.tolist() == [1]
    assert done_fb.from_prev is None  # recovered cleanly to sync accounting
    assert fb_plans.verify_fallback_starts == [[7]]  # freshly settled start, not stale [4]
    spec_fb.settle()
    assert batch.committed(0) == 8

    # Draft-extend fallback on async_step=True commits before eager draft fallback and refreshes starts.
    class _ChainFallbackPlans:
        def __init__(self) -> None:
            self.supports_greedy_verify = False
            self.replayed_greedy = False
            self.has_replayed_extend = True
            self.draft_starts: list[list[int]] = []
            self.events: list[str] = []

        def supports_dev_spec(self, n: int, steps: int, *, sync_bucket: int = 0) -> bool:
            return True

        def draft_chain_dev(self, batch: Any, n: int, idx_dev: Tensor, start_dev: Tensor, *, sync_bucket: int = 0) -> Tensor:
            return torch.full((n, 3), 5, dtype=torch.int64)

        def draft_decode_dev(self, batch: Any, n: int, idx_dev: Tensor, input_ids: Tensor, positions: Tensor,
                             hidden: Tensor, *, sync_bucket: int = 0) -> None:
            return None

        def verify_dev(self, batch: Any, rids: Sequence[int], idx_dev: Tensor, start_dev: Tensor,
                       start_lb: Sequence[int], input_ids: Tensor, positions: Tensor,
                       *, sync_bucket: int = 0, greedy: bool = False) -> tuple[Tensor, Tensor]:
            return torch.zeros((len(rids) * 4, 16)), torch.zeros((len(rids) * 4, 8))

        def draft_extend_fast(self, n: int, input_ids: Tensor, last_index: Tensor) -> None:
            return None  # triggers fallback

        def draft(self, batch: Any, view: BatchPlan, input_ids: Tensor, positions: Tensor, hidden: Tensor,
                  last_index: Tensor, *, sync_bucket: int = 0) -> tuple[Tensor, Tensor]:
            self.events.append("draft")
            self.draft_starts.append([int(x) for x in view.positions.values()])
            return torch.zeros((last_index.shape[0], 16)), torch.zeros((last_index.shape[0], 8))

        def prefill_hidden(self, batch: Any, plan: BatchPlan, input_ids: Tensor, positions: Tensor,
                           last_index: Tensor) -> tuple[Tensor, Tensor]:
            return torch.zeros((last_index.shape[0], 16)), torch.zeros((input_ids.shape[0], 8))

        def commit(self, steps: Tensor, track_steps: Tensor, *, after_event: Any = None) -> None:
            self.events.append("commit")

    cfb_batch = _AsyncBatchStub()
    cfb_plans = _ChainFallbackPlans()
    spec_cfb = Speculative(cfb_plans, cfb_batch, _SamplerStub(), 4, 8, "f32", async_overlap=True)
    spec_cfb.prefill(prefill_plan, [0], [4], [0], torch.tensor([1, 2, 3, 4]), torch.arange(4), torch.tensor([3]))
    spec_cfb.decode(dec_plan, [0], [4], torch.tensor([9]), ([], [], []), async_step=False)
    spec_cfb._pending[0].event = type("PendingEv", (), {"query": lambda _s: False, "synchronize": lambda _s: None})()
    cfb_plans.draft_starts.clear()
    cfb_plans.events.clear()
    spec_cfb.supersede(RowDelta(), dec_plan, is_async_decode=True)
    _, _, done_cfb = spec_cfb.decode(dec_plan, [0], [4], torch.tensor([6]), ([], [], []), async_step=True)
    assert done_cfb.from_prev is None
    assert cfb_plans.draft_starts == [[5]]  # settled 4 + 1 from step 1, not stale 4
    assert cfb_plans.events == ["commit", "draft"]  # commit ran before eager draft fallback
    spec_cfb.settle()
    assert cfb_batch.committed(0) == 6

    # Chain drafter (drafter=None) prefill with sample_at=[] and partial sample_at=[1].
    chain_cont_batch = _AsyncBatchStub()
    chain_cont_batch.rows[0].committed = None
    chain_cont_batch.rows[0].has_drafts = False
    chain_cont_batch.rows[1] = type(
        "Row", (), {"sampling": SamplingParams(temperature=0.0), "has_drafts": False,
                    "has_previous": False, "committed": None, "ids": {"kv.custom": [2, 3]}}
    )()
    spec_cc = Speculative(_ChainFallbackPlans(), chain_cont_batch, _SamplerStub(), 4, 8, "f32")
    cont_plan = BatchPlan(
        Column.of("i32", [0, 1]), Column.of("i32", [2, 2]), Column.of("i32", [0, 0]),
        Column.of("i64", [1, 2, 3, 4]), Column.of("u8", [0, 0]), "prefill", 0, 4,
        Column.of("i64", [99, 100]),
    )
    out_empty, _ = spec_cc.prefill(
        cont_plan, [0, 1], [2, 2], [0, 0], torch.tensor([1, 2, 3, 4]), torch.tensor([0, 1, 0, 1]),
        torch.empty(0, dtype=torch.int64), sample_at=[], row_ends=torch.tensor([1, 3]),
    )
    assert out_empty.numel() == 0 and chain_cont_batch.committed(0) is None and chain_cont_batch.committed(1) is None
    part_plan = BatchPlan(
        Column.of("i32", [0, 1]), Column.of("i32", [2, 2]), Column.of("i32", [0, 0]),
        Column.of("i64", [1, 2, 3, 4]), Column.of("u8", [0, 0]), "prefill", 0, 4,
        Column.of("i64", [99, -1]),
    )
    out_part, _ = spec_cc.prefill(
        part_plan, [0, 1], [2, 2], [0, 0], torch.tensor([1, 2, 3, 4]), torch.tensor([0, 1, 0, 1]),
        torch.tensor([3]), sample_at=[1], row_ends=torch.tensor([1, 3]),
    )
    assert out_part.tolist() == [9] and chain_cont_batch.committed(0) is None and chain_cont_batch.committed(1) == 2

    # 2. IMPORTANT #3: StaleGraph returns None under auto (required=False) and raises under required=True.
    class _StaleGraphStub:
        def run_dev(self, *args: Any, **kwargs: Any) -> Any:
            raise StaleGraph("closed")

        def run_fast(self, *args: Any, **kwargs: Any) -> Any:
            raise StaleGraph("closed")

    for req in (False, True):
        sp = Plans(object(), [], required=req)
        sp.deps = type("Deps", (), {"valid": lambda _s: True})()  # type: ignore[assignment]
        stale = _StaleGraphStub()
        sp.verify_graphs[2] = cast(Any, stale)
        sp.draft_graphs[2] = cast(Any, stale)
        sp.draft_chain_graphs[2] = cast(Any, stale)
        z = torch.zeros(1, dtype=torch.int64)
        h = torch.zeros((1, 8))
        if req:
            with pytest.raises(StaleGraph):
                sp.verify_dev(cast(Any, batch), [0], z, z, [0], z, z)
            with pytest.raises(StaleGraph):
                sp.draft_chain_dev(cast(Any, batch), 1, z, z)
            with pytest.raises(StaleGraph):
                sp.draft_decode_dev(cast(Any, batch), 1, z, z, z, h)
            sp.replayed = cast(Any, type("V", (), {"extend": stale})())
            with pytest.raises(StaleGraph):
                sp.draft_extend_fast(1, z, z)
        else:
            assert sp.verify_dev(cast(Any, batch), [0], z, z, [0], z, z) is None
            assert sp.draft_chain_dev(cast(Any, batch), 1, z, z) is None
            assert sp.draft_decode_dev(cast(Any, batch), 1, z, z, z, h) is None
            sp.replayed = cast(Any, type("V", (), {"extend": stale})())
            assert sp.draft_extend_fast(1, z, z) is None

    # 3. IMPORTANT #4 & NIT #3: Draft-only backend gets release_graphs() on close() + empty backends rejected.
    with pytest.raises(ValueError, match="at least one draft backend"):
        DraftChainGraphPlan(2, 4, torch.device("cpu"), [])

    class _CountingBackend(_PlainBackend):
        def __init__(self, name: str) -> None:
            super().__init__(name)
            self.released = 0

        def release_graphs(self) -> None:
            self.released += 1

    main_b = _CountingBackend("main")
    draft_only_b = _CountingBackend("draft_only")
    cp = Plans(object(), [main_b], draft_backends=[draft_only_b])
    cp.idle_graph = type("Idle", (), {"close": lambda _s: None})()
    cp.close()
    assert main_b.released == 1 and draft_only_b.released == 1

    # 4. IMPORTANT #5: GreedyVerifyModel logits_from_hidden runs in inference_mode() + warmup invokes greedy path.
    class _InplaceGreedyModel:
        def __init__(self) -> None:
            self.forward_hidden_calls = 0
            self.greedy_calls = 0
            self.logits_calls = 0

        def forward_hidden(self, input_ids: Tensor, positions: Tensor, last_index: Tensor) -> tuple[Tensor, Tensor]:
            self.forward_hidden_calls += 1
            return torch.zeros((input_ids.shape[0], 16)), torch.zeros((input_ids.shape[0], 8))

        def forward_verify_greedy_and_hidden(
            self, input_ids: Tensor, positions: Tensor, last_index: Tensor
        ) -> tuple[Tensor, Tensor, Tensor]:
            self.greedy_calls += 1
            n = input_ids.shape[0]
            return torch.full((n,), 3, dtype=torch.int64), torch.ones((n, 8)), torch.zeros((n, 8))

        def logits_from_hidden(self, hidden: Tensor) -> Tensor:
            self.logits_calls += 1
            assert torch.is_inference_mode_enabled()
            hidden.add_(1.0)  # would raise outside inference_mode on an inference tensor!
            return torch.zeros((hidden.shape[0], 16))

    gm = _InplaceGreedyModel()
    eager_verify_padding_step(cast(Any, batch), gm, [main_b], [], torch.device("cpu"), 4)
    assert gm.forward_hidden_calls == 1 and gm.greedy_calls == 1

    gp = Plans(gm, [main_b])
    vg = VerifyGraphPlan(2, 4, torch.device("cpu"), [main_b])
    vg.greedy_in_graph = True
    with torch.inference_mode():
        vg.final_hidden = torch.ones((8, 8))
    out_greedy = gp._finish_verify_out(vg, (torch.zeros(4, dtype=torch.int64), torch.zeros((4, 8))), greedy=True)
    assert gp.replayed_greedy and out_greedy[0].shape == (4,) and gm.logits_calls == 0
    out_sample = gp._finish_verify_out(vg, (torch.zeros(4, dtype=torch.int64), torch.zeros((4, 8))), greedy=False)
    assert not gp.replayed_greedy and out_sample[0].shape == (4, 16) and gm.logits_calls == 1

    # 5. IMPORTANT #7 & #8: Real PersistentBatch AsyncSpecBatch bounds (queue cap, max_context_len,
    # mounted_pages + StateAssign), mixed prev=True/prev=False batch, and partial delta.removed.
    real_batch = RealPersistentBatch(TorchEagerPlatform(), max_rows=4, max_context_len=32, page_size=16)
    assert isinstance(real_batch, AsyncSpecBatch)
    real_batch.apply(
        RowDelta(
            full=True,
            added=[
                AddedRow(0, 100, SamplingParams(temperature=0.0)),
                AddedRow(1, 101, SamplingParams(temperature=0.0)),
            ],
        ),
        StateOps(assign=[StateAssign("kv.paged", Column.of("i32", [0, 1]), Column.of("i32", [0, 1, 2]),
                                     Column.of("i32", [0, 1]))]),
    )
    rb_plans = _DevPlansStub(drafter)
    rb_spec = Speculative(rb_plans, real_batch, _SamplerStub(), 4, 8, "f32", async_overlap=True, drafter=drafter)
    prefill2 = BatchPlan(
        Column.of("i32", [0, 1]), Column.of("i32", [10, 4]), Column.of("i32", [0, 0]),
        Column.of("i64", list(range(14))), Column.of("u8", [0, 0]), "prefill", 0, 4,
    )
    rb_spec.prefill(prefill2, [0, 1], [10, 4], [0, 0], torch.arange(14),
                    torch.cat([torch.arange(10), torch.arange(4)]), torch.tensor([9, 13]))
    dec2 = BatchPlan(
        Column.of("i32", [0, 1]), Column.of("i32", [1, 1]), Column.of("i32", [10, 4]),
        Column.of("i64", []), Column.of("u8", [1, 1]), "decode", 0, 4,
    )
    rb_spec.decode(dec2, [0, 1], [10, 4], torch.tensor([9, 9]), ([], [], []), async_step=False)
    rb_spec._pending[0].event = type("PendingEv", (), {"query": lambda _s: False, "synchronize": lambda _s: None})()
    # Row 0 has _row_ub=14, 1 mounted page (16 tokens): 14 + 4 = 18 > 16 -> rejected without extra page!
    assert not rb_spec.can_async_decode(RowDelta(), dec2, torch.device("cpu"), StateOps())
    # Adding 1 page for row 0 makes mounted capacity 32 >= 18 -> accepted!
    extra_page = StateOps(assign=[StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 1]),
                                              Column.of("i32", [2]))])
    assert rb_spec.can_async_decode(RowDelta(), dec2, torch.device("cpu"), extra_page)
    # Pushing row 0 close to max_context_len=32 rejects even with enough pages.
    rb_spec._row_ub[0] = 29
    assert not rb_spec.can_async_decode(RowDelta(), dec2, torch.device("cpu"), extra_page)
    rb_spec._row_ub[0] = 14
    # Queue cap >= 3 rejects async decode.
    rb_spec._pending.append(rb_spec._pending[0])
    rb_spec._pending.append(rb_spec._pending[0])
    assert len(rb_spec._pending) == 3
    assert not rb_spec.can_async_decode(RowDelta(), dec2, torch.device("cpu"), extra_page)
    rb_spec._pending.pop()
    rb_spec._pending.pop()
    # Mixed prev=True (row 0) + prev=False (row 1) batch is accepted when row 1 has settled drafts.
    mixed_dec = BatchPlan(
        Column.of("i32", [0, 1]), Column.of("i32", [1, 1]), Column.of("i32", [10, 4]),
        Column.of("i64", [7]), Column.of("u8", [1, 0]), "decode", 0, 4,
    )
    assert rb_spec.can_async_decode(RowDelta(), mixed_dec, torch.device("cpu"), extra_page)
    # Partial delta.removed drops row 1 from _pending while keeping row 0 with tight bounds.
    real_batch.apply(RowDelta(removed=Column.of("i32", [1])), extra_page)
    rb_spec.supersede(RowDelta(removed=Column.of("i32", [1])), BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [10]),
        Column.of("i64", []), Column.of("u8", [1]), "decode", 0, 4,
    ), is_async_decode=True)
    assert len(rb_spec._pending) == 1 and 1 in rb_spec._pending[0].superseded
    assert 0 in rb_spec._row_lb and 1 not in rb_spec._row_lb
    rb_spec.settle()
    assert real_batch.committed(0) == 13

    # 6. sync_bucket mismatch on draft fails fast consistently with verify.
    class _NoBucketDraftPlans:
        supports_greedy_verify = False
        replayed_greedy = False
        has_replayed_extend = False

        def draft(self, batch: Any, view: BatchPlan, input_ids: Tensor, positions: Tensor, hidden: Tensor,
                  last_index: Tensor) -> tuple[Tensor, Tensor]:
            return torch.zeros((len(view.rows), 16)), torch.zeros((len(view.rows), 8))

        def verify(self, batch: Any, view: BatchPlan, input_ids: Tensor, positions: Tensor,
                   *, sync_bucket: int = 0) -> tuple[Tensor, Tensor]:
            return torch.zeros((len(view.rows) * 4, 16)), torch.zeros((len(view.rows) * 4, 8))

        def commit(self, steps: Tensor, track_steps: Tensor) -> None:
            pass

    nb_batch = _AsyncBatchStub()
    nb_batch.prepare_spec(4, 8, "f32")
    nb_spec = Speculative(_NoBucketDraftPlans(), nb_batch, _SamplerStub(), 4, 8, "f32")
    bucket_plan = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [4]),
        Column.of("i64", []), Column.of("u8", [1]), "decode", 2, 4,
    )
    with pytest.raises(RuntimeError, match="plan@1 draft does not support sync_bucket=2"):
        nb_spec.decode(bucket_plan, [0], [4], torch.tensor([9]), ([], [], []))

    # 7. PlanUnit & ExecutorUnit reject simultaneous spec_plugin + block_drafter; ExecutorUnit live
    # spec.async_overlap toggle and PyTorchExecutor.submit() + synchronize() work end-to-end.
    states = [StateDecl("kv.paged", 0, {"k": ((16, 1, 8), "bf16")}, "request", tokens_per_item=16)]
    both_model = type(
        "BothModel", (),
        {"assembly": Assembly([], states, []), "backends": {}, "stores": {},
         "spec_plugin": _DummySpecPlugin(), "block_drafter": drafter,
         "draft_tokens": 4, "hidden_size": 8, "dtype": "f32"},
    )()
    plan_cfg = {
        "plan.cuda_graph": "off", "plan.graph_memory_bytes": 1 << 20, "plan.graph_buckets": [],
        "plan.draft_chain_graph": False, "batch.max_rows": 8, "holder.sleep": False,
    }
    with pytest.raises(ValueError, match="both spec_plugin and block_drafter"):
        PlanUnit(_FakeCtx({
            "model@1": _proxy("model@1", both_model),
            "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
            "worker.batch@1": _proxy("worker.batch@1", _FakeBatch()),
            "state.weights@1": _proxy("state.weights@1", object()),
        }), plan_cfg)

    exe_cfg = {
        "spec.algorithm": "block_draft", "spec.num_steps": 3, "spec.eagle_topk": 1,
        "spec.num_draft_tokens": 4, "spec.async_overlap": True,
    }
    with pytest.raises(ValueError, match="both spec_plugin and block_drafter"):
        ExecutorUnit(_FakeCtx({
            "model@1": _proxy("model@1", both_model),
            "worker.batch@1": _proxy("worker.batch@1", real_batch),
            "plan@1": _proxy("plan@1", rb_plans),
            "layers.sampler@1": _proxy("layers.sampler@1", _SamplerStub()),
        }), exe_cfg)

    good_exe_model = type(
        "GoodExeModel", (),
        {"assembly": Assembly([], states, []), "backends": {}, "stores": {},
         "block_drafter": drafter, "draft_tokens": 4, "hidden_size": 8, "dtype": "f32"},
    )()
    exe_batch = RealPersistentBatch(TorchEagerPlatform(), max_rows=4, max_context_len=64, page_size=16)
    exe_plans = _DevPlansStub(drafter)
    exe_ctx = _FakeCtx({
        "model@1": _proxy("model@1", good_exe_model),
        "worker.batch@1": _proxy("worker.batch@1", exe_batch),
        "plan@1": _proxy("plan@1", exe_plans),
        "layers.sampler@1": _proxy("layers.sampler@1", _SamplerStub()),
    })
    exe_unit = ExecutorUnit(exe_ctx, exe_cfg)
    exe_inst = cast(PyTorchExecutor, exe_ctx.provided["executor@1"])
    assert exe_inst.spec is not None and exe_inst.spec.async_overlap is True
    # Live config toggle false -> true updates exe_inst.spec.async_overlap cleanly.
    assert "spec.async_overlap" in exe_ctx.config_cbs
    exe_ctx.config_cbs["spec.async_overlap"](False)
    assert exe_inst.spec.async_overlap is False
    exe_ctx.config_cbs["spec.async_overlap"](True)
    assert exe_inst.spec.async_overlap is True
    # End-to-end submit() prefill -> decode -> async overlap decode -> synchronize().
    s0 = exe_inst.submit(
        1,
        RowDelta(full=True, added=[AddedRow(0, 100, SamplingParams(temperature=0.0))]),
        BatchPlan(Column.of("i32", [0]), Column.of("i32", [4]), Column.of("i32", [0]),
                  Column.of("i64", [1, 2, 3, 4]), Column.of("u8", [0]), "prefill", 0, 4),
        StateOps(assign=[StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 2]),
                                     Column.of("i32", [0, 1]))]),
    )
    assert not hasattr(s0, "reason")
    s1 = exe_inst.submit(
        2, RowDelta(),
        BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [4]),
                  Column.of("i64", []), Column.of("u8", [1]), "decode", 0, 4),
        StateOps(),
    )
    assert not hasattr(s1, "reason")
    exe_inst.spec._pending[0].event = type("PendingEv", (), {"query": lambda _s: False, "synchronize": lambda _s: None})()
    s2 = exe_inst.submit(
        3, RowDelta(),
        BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [4]),
                  Column.of("i64", []), Column.of("u8", [1]), "decode", 0, 4),
        StateOps(),
    )
    assert not hasattr(s2, "reason")
    assert exe_plans.verify_dev_calls == 2
    assert exe_plans.verify_dev_log[1] == ([7], [7, 8, 9, 10], [5])
    exe_inst.synchronize()
    assert not exe_inst.spec._pending and exe_batch.committed(0) == 8
    assert exe_unit is not None


def test_holder_size_supports_extra_item_bytes_and_fixed_items() -> None:
    """``StateHolder.size`` supports auxiliary per-item bytes and fixed-size slot pools."""
    decls = [
        StateDecl("kv.paged", 0, {"k": ((16, 1, 64), "bf16")}, "request", tokens_per_item=16),  # 2048 B
        StateDecl("swa.slots", 1, {"r": ((64, 64), "bf16")}, "slot"),  # 8192 B
    ]
    holder = Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.5, max_slots=0, cpu_bytes=1 << 20)
    sized = holder.size(decls, 0, extra_item_bytes={"kv.paged": 2048}, fixed_items={"swa.slots": 10})
    assert sized["swa.slots"] == 10
    # Budget: 1 MiB - padding(4096 + 8192) - 10 * 8192 = 954,368 B; each kv item = 4096 B -> 233 pages.
    assert sized["kv.paged"] == (1048576 - (4096 + 8192) - 10 * 8192) // 4096

    asleep_holder = Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.5, max_slots=0, cpu_bytes=1 << 20, asleep=True)
    assert asleep_holder.size(decls, 0, fixed_items={"swa.slots": 10}) == {"kv.paged": 1, "swa.slots": 1}

    # When all paged kinds are pinned via fixed_items, remaining auto slot kinds use 100% of remaining budget
    # (not just state_ratio/(1+state_ratio)), and an oversized max_slots fails loudly instead of over-committing.
    slot_auto_holder = Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.0, max_slots=0, cpu_bytes=1 << 20)
    pinned_kv = slot_auto_holder.size(decls, 0, fixed_items={"kv.paged": 100})
    assert pinned_kv["kv.paged"] == 100
    expected_slots = (1048576 - (2048 + 8192) - 100 * 2048) // 8192
    assert pinned_kv["swa.slots"] == expected_slots

    overcommit_holder = Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.5, max_slots=1000, cpu_bytes=1 << 20)
    with pytest.raises(RuntimeError, match="the states do not fit"):
        overcommit_holder.size(decls, 0, fixed_items={"kv.paged": 100})


@pytest.mark.covers(edges=("call", "state"), kinds=("logic", "state"))
def test_holder_plan_and_executor_support_int64_capacities_and_promote_batch_tables() -> None:
    """``Holder``, ``PlanUnit``, and ``PyTorchExecutor`` support ``int64``-range capacities, keep
    ``PersistentBatch`` tables in ``int32`` when ``int32`` suffices, promote them to ``int64`` up
    front when capacities exceed ``int32`` physical slots, and enforce the ``int64`` ceiling."""
    decls = [
        StateDecl("kv.paged", 0, {"k": ((16, 1, 1), "u8")}, "request", tokens_per_item=16),  # 16 B/page
        StateDecl("swa.slots", 1, {"r": ((16,), "u8")}, "slot"),  # 16 B/slot
    ]
    max_i32_pages = (1 << 31) // 16 - 1
    max_i64_pages = (1 << 63) // 16 - 1
    max_i64_slots = (1 << 63) - 1

    # Holder allocates > max_i32_pages cleanly when device/CPU budget fits.
    large_holder = Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.1, max_slots=16, cpu_bytes=1 << 33)
    sized_large = large_holder.size(decls, 0)
    assert sized_large["kv.paged"] > max_i32_pages

    with pytest.raises(ValueError, match="int64 slot limit"):
        large_holder.size(decls, 0, fixed_items={"kv.paged": max_i64_pages + 1})
    with pytest.raises(ValueError, match="must be >= 0"):
        large_holder.size(decls, 0, fixed_items={"kv.paged": -1})
    with pytest.raises(ValueError, match="int64 slot limit"):
        Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.5, max_slots=max_i64_slots + 1,
               cpu_bytes=1 << 33).size(decls, 0)
    asleep_holder = Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.5, max_slots=16,
                           cpu_bytes=1 << 33, asleep=True)
    with pytest.raises(ValueError, match="must be >= 0"):
        asleep_holder.size(decls, 0, fixed_items={"kv.paged": -1})
    with pytest.raises(ValueError, match="int64 slot limit"):
        asleep_holder.size(decls, 0, fixed_items={"kv.paged": max_i64_pages + 1})
    assert asleep_holder.size(decls, 0, fixed_items={"kv.paged": 8}) == {"kv.paged": 1, "swa.slots": 1}

    plan_cfg = {
        "plan.cuda_graph": "off", "plan.graph_memory_bytes": 1 << 20, "plan.graph_buckets": [],
        "plan.draft_chain_graph": False, "batch.max_rows": 4, "holder.sleep": False,
    }
    exe_cfg = {
        "spec.algorithm": "", "spec.num_steps": 3, "spec.eagle_topk": 1,
        "spec.num_draft_tokens": 4, "spec.async_overlap": False,
    }
    attn_proxy = _proxy("layers.custom_attn@1", _PlainBackend("custom_attn"))

    def make_model(kv_cap: int, slot_cap: int) -> Any:
        kv_store = type("Store", (), {"capacity": lambda _s: kv_cap})()
        slot_store = type("Store", (), {"capacity": lambda _s: slot_cap})()
        return type(
            "M", (),
            {
                "assembly": Assembly(["layers.custom_attn@1"], decls, []),
                "backends": {"layers.custom_attn@1": attn_proxy},
                "stores": {"kv.paged": kv_store, "swa.slots": slot_store},
            },
        )()

    # 1. Exact int32 ceiling keeps req_to_token and slots.swa.slots in torch.int32.
    b32 = RealPersistentBatch(TorchEagerPlatform(), max_rows=2, max_context_len=32, page_size=16)
    m32 = make_model(max_i32_pages, (1 << 31) - 1)
    p32 = PlanUnit(_FakeCtx({
        "model@1": _proxy("model@1", m32),
        "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
        "worker.batch@1": _proxy("worker.batch@1", b32),
        "state.weights@1": _proxy("state.weights@1", object()),
    }), plan_cfg)
    b32.prepare(["swa.slots"])
    assert b32.binding.buffers()["req_to_token"].dtype == torch.int32
    assert b32.binding.buffers()["slots.swa.slots"].dtype == torch.int32
    b32.free()

    # 2. One item above int32 ceiling promotes req_to_token and slots.swa.slots to torch.int64 in PlanUnit.
    b64 = RealPersistentBatch(TorchEagerPlatform(), max_rows=2, max_context_len=32, page_size=16)
    m64 = make_model(max_i32_pages + 1, 1 << 31)
    PlanUnit(_FakeCtx({
        "model@1": _proxy("model@1", m64),
        "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
        "worker.batch@1": _proxy("worker.batch@1", b64),
        "state.weights@1": _proxy("state.weights@1", object()),
    }), plan_cfg)
    b64.prepare(["swa.slots"])
    assert b64.binding.buffers()["req_to_token"].dtype == torch.int64
    assert b64.binding.buffers()["slots.swa.slots"].dtype == torch.int64
    b64.free()

    # 3. Direct PyTorchExecutor promotes batch tables for int64 capacities and enforces int64 ceiling.
    direct_batch = RealPersistentBatch(TorchEagerPlatform(), max_rows=2, max_context_len=32, page_size=16)
    ok_kv = type("Store", (), {"capacity": lambda _s: 3 * 10 ** 9})()
    ok_slot = type("Store", (), {"capacity": lambda _s: 3 * 10 ** 9})()
    direct_exe = PyTorchExecutor(TorchEagerPlatform(), direct_batch, cast(Any, p32.plans), _SamplerStub(),
                                 {"kv.paged": ok_kv, "swa.slots": ok_slot})
    direct_batch.prepare(["swa.slots"])
    assert direct_exe.capacity().items == {"kv.paged": 3 * 10 ** 9, "swa.slots": 3 * 10 ** 9}
    assert direct_batch.binding.buffers()["req_to_token"].dtype == torch.int64
    assert direct_batch.binding.buffers()["slots.swa.slots"].dtype == torch.int64

    over_kv = type("Store", (), {"capacity": lambda _s: max_i64_pages + 1})()
    with pytest.raises(ValueError, match="int64 slot"):
        PyTorchExecutor(TorchEagerPlatform(), direct_batch, cast(Any, p32.plans), _SamplerStub(),
                        {"kv.paged": over_kv})
    over_slot = type("Store", (), {"capacity": lambda _s: 1 << 63})()
    with pytest.raises(ValueError, match="int64 slot"):
        PyTorchExecutor(TorchEagerPlatform(), direct_batch, cast(Any, p32.plans), _SamplerStub(),
                        {"swa.slots": over_slot}, capacity_limits={"swa.slots": 1 << 63})
    with pytest.raises(ValueError, match="non-negative"):
        PyTorchExecutor(TorchEagerPlatform(), direct_batch, cast(Any, p32.plans), _SamplerStub(),
                        {"swa.slots": ok_slot}, capacity_limits={"swa.slots": -1})

    # 4. Atomic store capacity rejection leaves batch tables, spec buffers, and generation unchanged.
    atomic_batch = RealPersistentBatch(TorchEagerPlatform(), max_rows=2, max_context_len=32, page_size=16)
    atomic_batch.prepare_spec(3, 8, "f32")
    atomic_batch.binding.buffers()["spec.hidden"].fill_(9.0)
    atomic_gen_before = atomic_batch.binding.generation
    bad_slot_neg = type("Store", (), {"capacity": lambda _s: -1})()
    with pytest.raises(ValueError, match="int64 slot limit"):
        PyTorchExecutor(TorchEagerPlatform(), atomic_batch, cast(Any, p32.plans), _SamplerStub(),
                        {"kv.paged": ok_kv, "swa.slots": bad_slot_neg})
    bad_spec_model = type(
        "BadSpecM", (),
        {
            "assembly": Assembly(["layers.custom_attn@1"], decls, []),
            "backends": {"layers.custom_attn@1": attn_proxy},
            "stores": {"kv.paged": ok_kv, "swa.slots": bad_slot_neg},
            "draft_tokens": 4,
            "hidden_size": 8,
            "dtype": "f32",
        },
    )()
    with pytest.raises(ValueError, match="int64 slot limit"):
        PlanUnit(_FakeCtx({
            "model@1": _proxy("model@1", bad_spec_model),
            "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
            "worker.batch@1": _proxy("worker.batch@1", atomic_batch),
            "state.weights@1": _proxy("state.weights@1", object()),
        }), plan_cfg)
    assert atomic_batch.binding.buffers()["req_to_token"].dtype == torch.int32
    assert atomic_batch.binding.generation == atomic_gen_before
    assert atomic_batch.spec == (3, 8, "f32")
    assert float(atomic_batch.binding.buffers()["spec.hidden"][0, 0].item()) == 9.0
    atomic_batch.free()

    # 5. Dynamic promotion mid-submit invalidates a captured GraphPlan instead of replaying stale buffers,
    # and StateCopy out-of-capacity IDs fail before mutating batch.rows.
    from core.contracts.records import StateCopy
    from core.plan.graph import Dependencies, GraphPlan

    dyn_batch = RealPersistentBatch(TorchEagerPlatform(), max_rows=2, max_context_len=32, page_size=16)

    class _TableReadingModel:
        def __init__(self, b: RealPersistentBatch) -> None:
            self.b = b
            self.last_slot_seen = -1

        def forward(self, input_ids: Tensor, positions: Tensor, last_index: Tensor) -> Tensor:
            r2t = self.b.binding.buffers()["req_to_token"]
            self.last_slot_seen = int(r2t[1, 0].item())
            return torch.zeros((last_index.shape[0], 8))

    class _CpuRecorder:
        from contextlib import contextmanager

        @contextmanager
        def warmup(self) -> Any:
            yield

        @contextmanager
        def capture(self) -> Any:
            captured_r2t = dyn_batch.binding.buffers()["req_to_token"]

            class _FakeGraph:
                def replay(self) -> None:
                    with torch.inference_mode():
                        tr_model.last_slot_seen = int(captured_r2t[1, 0].item())
                        assert g1.output is not None
                        g1.output.zero_()

                def close(self) -> None:
                    pass

            yield _FakeGraph()

    tr_model = _TableReadingModel(dyn_batch)
    plain_b = _PlainBackend("attn")
    small_store = type("Store", (), {"capacity": lambda _s: 16, "scratch": lambda _s: [0],
                                     "clear": lambda _s, _ids: None, "copy": lambda _s, _a, _b: None,
                                     "bind": lambda _s, _l: _DummyBinding()})()
    dyn_batch_proxy = _proxy("worker.batch@1", dyn_batch)
    cat_proxy = _proxy("kernels.catalog@1", _FakeCatalog())
    g1 = GraphPlan(1, torch.device("cpu"), [plain_b])
    g1.capture(dyn_batch, tr_model, [small_store], _CpuRecorder())
    dyn_plans = Plans(tr_model, [plain_b], required=False)
    dyn_plans.graphs = {1: g1}
    dyn_plans.deps = Dependencies([dyn_batch_proxy], [lambda: dyn_batch.binding], cat_proxy)
    dyn_exe = PyTorchExecutor(TorchEagerPlatform(), dyn_batch, dyn_plans, _SamplerStub(),
                              {"kv.paged": type("S", (), {"capacity": lambda _s: max_i64_pages,
                                                          "clear": lambda _s, _ids: None,
                                                          "copy": lambda _s, _a, _b: None})()})
    # Reset back to i32 before submit to exercise dynamic promotion during submit().
    dyn_batch.ensure_capacity("kv.paged", 16)
    g1.capture(dyn_batch, tr_model, [small_store], _CpuRecorder())
    dyn_plans.deps = Dependencies([dyn_batch_proxy], [lambda: dyn_batch.binding], cat_proxy)

    sp = SamplingParams(temperature=0.0)
    dyn_exe.submit(
        1,
        RowDelta([AddedRow(0, 10, sp)], full=True),
        BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [0]),
                  Column.of("i64", [5]), Column.of("u8", [0]), "prefill", 0, 0),
        StateOps(assign=[StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 1]),
                                     Column.of("i32", [0]))]),
    )
    # Decode step dynamically promotes req_to_token to int64 -> must NOT replay stale i32 graph!
    dyn_exe.submit(
        2,
        RowDelta(),
        BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [16]),
                  Column.of("i64", []), Column.of("u8", [1]), "decode", 1, 0),
        StateOps(assign=[StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 1]),
                                     Column.of("i32", [max_i32_pages]))]),
    )
    assert dyn_batch.binding.buffers()["req_to_token"].dtype == torch.int64
    assert tr_model.last_slot_seen == 16  # eager forward ran on the new int64 table

    # Out-of-capacity StateCopy in submit() fails before mutating dyn_batch.rows.
    capped_exe = PyTorchExecutor(TorchEagerPlatform(), dyn_batch, dyn_plans, _SamplerStub(),
                                 {"kv.paged": small_store})
    with pytest.raises(ValueError, match="outside store capacity"):
        capped_exe.submit(
            3,
            RowDelta([AddedRow(1, 99, sp)]),
            BatchPlan(Column.of("i32", [1]), Column.of("i32", [1]), Column.of("i32", [0]),
                      Column.of("i64", [7]), Column.of("u8", [0]), "prefill", 0, 0),
            StateOps(copy=[StateCopy("kv.paged", "before", Column.of("i32", [0]), Column.of("i32", [16]))]),
        )
    assert 1 not in dyn_batch.rows

    # 6. DraftChainGraphPlan rejects int32 out_loc layout buffers when req_to_token is int64.
    class _NarrowDraftBackend(_PlainBackend):
        def supports_draft_chain_dev(self, device: Any) -> bool:
            return True

        def draft_graph_layout(self, size: int) -> Any:
            return type("L", (), {
                "row_indices": torch.ones(size, dtype=torch.int64),
                "out_loc": torch.zeros(size, dtype=torch.int32),
                "token_seq_lens": torch.ones(size, dtype=torch.int32),
            })()

        def prepare_draft_chain_dev(self, batch: Any, size: int, idx_dev: Tensor) -> bool:
            return True

    dyn_batch.prepare_spec(4, 8, "f32")
    dcg = DraftChainGraphPlan(1, 4, torch.device("cpu"), [_NarrowDraftBackend("narrow")])
    with pytest.raises(ValueError, match="torch.int64"):
        dcg._forward_chain(cast(Any, dyn_batch), object())

    # 7. Device-table update failure during batch.apply() invalidates batch on both populated and empty submit.
    from core.contracts.records import Resync

    for empty_step in (False, True):
        fail_batch = RealPersistentBatch(TorchEagerPlatform(), max_rows=2, max_context_len=32, page_size=16)
        fail_exe = PyTorchExecutor(TorchEagerPlatform(), fail_batch, dyn_plans, _SamplerStub(),
                                   {"kv.paged": type("S", (), {"capacity": lambda _s: max_i64_pages,
                                                               "clear": lambda _s, _ids: None,
                                                               "copy": lambda _s, _a, _b: None})()})
        fail_batch.apply(RowDelta([AddedRow(0, 10, sp)], full=True), StateOps())
        fail_batch.set_triton_all_page_assign(True)

        def boom_assign(*_args: Any) -> None:
            raise RuntimeError("simulated device table update failure")

        fail_batch._assign_pages_fn = boom_assign
        step_plan = (
            BatchPlan(Column.of("i32", []), Column.of("i32", []), Column.of("i32", []),
                      Column.of("i64", []), Column.of("u8", []), "decode", 0, 0)
            if empty_step else
            BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [0]),
                      Column.of("i64", [5]), Column.of("u8", [0]), "prefill", 0, 0)
        )
        with pytest.raises(RuntimeError, match="simulated device table update failure"):
            fail_exe.submit(
                1,
                RowDelta(),
                step_plan,
                StateOps(assign=[StateAssign("kv.paged", Column.of("i32", [0]), Column.of("i32", [0, 1]),
                                             Column.of("i64", [3 * 10 ** 9]))]),
            )
        fail_batch._assign_pages_fn = None
        assert fail_batch.rows[0].ids["kv.paged"] == [3 * 10 ** 9]
        assert fail_batch.rebuilt
        res = fail_exe.submit(
            2,
            RowDelta(),
            BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [0]),
                      Column.of("i64", [5]), Column.of("u8", [0]), "prefill", 0, 0),
            StateOps(),
        )
        assert isinstance(res, Resync)
        fail_batch.free()

    dyn_batch.free()
    assert exe_cfg is not None
    direct_batch.free()


def test_dynamic_runtime_probing_and_deploy_helpers(tmp_path: Path) -> None:
    """Package runtime probing is data-driven and deploy CLI helpers are model-agnostic."""
    pkg = PackageManifest(
        name="custom-kernels",
        version="0.1.0",
        category="kernel",
        description="test",
        root=tmp_path,
        compat=CompatSpec(python_packages=("json", "nonexistent_runtime_xyz_987")),
    )
    base = TargetProfile(device="cpu", python_version="3.12.0", runtimes=frozenset())
    augmented = augment_profile_runtimes(base, [pkg])
    assert "json" in augmented.runtimes and "nonexistent_runtime_xyz_987" not in augmented.runtimes

    # Respects without_runtimes and detect_runtimes=False.
    assert "json" not in augment_profile_runtimes(base, [pkg], without_runtimes=("json",)).runtimes
    assert augment_profile_runtimes(base, [pkg], detect_runtimes=False) == base

    # Spec algorithm normalization preserves custom names while keeping NEXTN alias.
    assert normalize_spec_algorithm("") == ""
    assert normalize_spec_algorithm("EAGLE") == "eagle"
    assert normalize_spec_algorithm("NEXTN") == "eagle"
    assert normalize_spec_algorithm("BlockDraft") == "blockdraft"

    # Registry UI sample target dynamically selects a model package without hardcoding names.
    assert sample_install_target({}) == "<model-pkg>"
    assert sample_install_target({"empty-pkg": []}) == "<model-pkg>"
    assert sample_install_target({
        "kernels-ref": [{"category": "kernel", "manifest": {"category": "kernel"}}],
        "my-llm": [{"category": "model", "manifest": {"category": "model"}}],
    }) == "my-llm"

    # Bare-core worker units do not declare state.kv.dtype (that belongs to state-kv-paged).
    keys = declared_config_keys(REPO, [UnitId("worker.batch"), UnitId("executors.pytorch")])
    assert "state.kv.dtype" not in keys and "batch.max_rows" in keys and "spec.algorithm" in keys


def test_pkg_init_then_install_probes_custom_package_runtimes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``pkg init`` followed by ``pkg install`` detects non-baseline ``compat.python_packages``."""
    import argparse

    from deploy.pkg.cli import register_pkg_subparser
    from deploy.pkg.env import profile_matches_local_host

    monkeypatch.setenv("RSINFER_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("RSINFER_PKG_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("RSINFER_REGISTRY", raising=False)

    def run_pkg(argv: list[str]) -> int:
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd", required=True)
        register_pkg_subparser(sub, REPO)
        ns = parser.parse_args(["pkg", *argv])
        return int(ns.func(ns))

    reg = tmp_path / "reg"
    for name, unit_id, service in (
        ("custom-rt-pkg", "policies.custom_rt", "policy.custom_rt@1"),
        ("extra-pkg", "policies.extra_rt", "policy.extra_rt@1"),
    ):
        pkg_dir = reg / name
        unit_dir = pkg_dir / "units" / "policies" / unit_id.split(".")[1]
        unit_dir.mkdir(parents=True)
        (unit_dir / "__init__.py").write_text("", encoding="utf-8")
        (pkg_dir / "package.toml").write_text(
            f'[package]\nname = "{name}"\nversion = "0.1.0"\ncategory = "policy"\n'
            'description = "Requires stdlib json as a runtime package"\n\n'
            '[compat]\nrsinfer = ">=0.1,<1.0"\ndevices = ["cpu", "cuda"]\npython_packages = ["json"]\n',
            encoding="utf-8",
        )
        (unit_dir / "unit.toml").write_text(
            f'[unit]\nid = "{unit_id}"\nkind = "logic"\nprocess = ["sched"]\n'
            f'entry = "{unit_id}.unit:Unit"\n\n[provides]\nservices = ["{service}"]\n',
            encoding="utf-8",
        )
        (unit_dir / "unit.py").write_text("class Unit:\n    def __init__(self, ctx, config):\n        pass\n",
                                          encoding="utf-8")

    ws = tmp_path / "ws"
    assert run_pkg(["init", "-w", str(ws), "--device", "cpu"]) == 0
    assert run_pkg(["install", "custom-rt-pkg", "extra-pkg", "-w", str(ws), "--registry", str(reg), "--no-builtin"]) == 0
    # pkg remove --reprobe also probes custom compat.python_packages for remaining packages.
    assert run_pkg(["remove", "extra-pkg", "-w", str(ws), "--registry", str(reg), "--no-builtin", "--reprobe"]) == 0

    # Cross-OS profile never probes local host runtimes.
    assert not profile_matches_local_host(TargetProfile(os_name="plan9", device="cpu"))
    # Cross-targeted workspace (--device cuda on a non-CUDA host) must NOT probe local host runtimes.
    if not torch.cuda.is_available():
        ws_cross = tmp_path / "ws-cross"
        assert run_pkg(["init", "-w", str(ws_cross), "--device", "cuda", "--arch", "sm100"]) == 0
        assert run_pkg(["install", "custom-rt-pkg", "-w", str(ws_cross), "--registry", str(reg), "--no-builtin"]) != 0
