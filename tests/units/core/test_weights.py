"""core.state.weights: declaration reconciliation, rollback refill, refit source and digest integrity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import safetensors.torch
import torch

from core.contracts.model import WeightDecl
from core.state.weights.unit import Refit, WeightStore
from platforms.torch_eager import TorchEagerPlatform


def _save_ckpt(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(tensors, str(path / "model.safetensors"))
    return path


def _copy_all(it: Any, params: Any) -> set[str]:
    loaded: set[str] = set()
    for name, tensor in it:
        if name in params:
            params[name].copy_(tensor)
            loaded.add(name)
    return loaded


def test_declare_drops_removed_weights_and_supports_in_place_fusion(tmp_path: Path) -> None:
    w1, w2 = torch.ones(4, 4), torch.full((4, 4), 2.0)
    ckpt = _save_ckpt(tmp_path / "ckpt", {"w1": w1, "w2": w2})
    store = WeightStore(TorchEagerPlatform(cuda=False), str(ckpt), 0)
    d1, d2, d12 = WeightDecl("w1", (4, 4), "f32"), WeightDecl("w2", (4, 4), "f32"), WeightDecl("w12", (8, 4), "f32")

    unreg1 = store.register(_copy_all)
    store.declare([d1, d2])
    store.load()
    unreg1()
    assert store.generation == 0 and set(store.decls) == {"w1", "w2"}

    def load_fused(it: Any, params: Any) -> set[str]:
        raw = dict(it)
        params["w12"].copy_(torch.cat([raw["w1"], raw["w2"]], dim=0))
        return {"w12"}

    unreg2 = store.register(load_fused)
    store.declare([d12])
    store.load()
    unreg2()
    assert store.generation == 1 and set(store.decls) == {"w12"} and set(store.buffers_) == {"w12"}
    assert torch.equal(store.tensors["w12"], torch.cat([w1, w2], dim=0))
    store.free()


def test_declare_rejects_duplicate_names_without_mutating_state(tmp_path: Path) -> None:
    ckpt = _save_ckpt(tmp_path / "ckpt", {"w1": torch.ones(4)})
    store = WeightStore(TorchEagerPlatform(cuda=False), str(ckpt), 0)
    d1 = WeightDecl("w1", (4,), "f32")
    unreg = store.register(_copy_all)
    store.declare([d1])
    store.load()

    buf_before = store.buffers_["w1"]
    with pytest.raises(ValueError, match="duplicate weight declaration 'w1'"):
        store.declare([d1, WeightDecl("w1", (8,), "f32")])

    assert store.generation == 0
    assert set(store.decls) == {"w1"} and store.filled == {"w1"}
    assert store.buffers_["w1"] is buf_before
    unreg()
    store.free()


def test_declare_remove_only_frees_cache_and_reloads_clean_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _save_ckpt(tmp_path / "ckpt", {"w1": torch.ones(4) * 3.0, "mtp.w": torch.ones(4) * 7.0})
    store = WeightStore(TorchEagerPlatform(cuda=False), str(ckpt), 0)
    d1, d_mtp = WeightDecl("w1", (4,), "f32"), WeightDecl("mtp.w", (4,), "f32")
    unreg = store.register(_copy_all)
    store.declare([d1, d_mtp])
    store.load()
    digest_main_before = store.content_digest_excluding(("mtp.",))
    assert store.loads == 1 and store.fills == 1

    # Simulate post-load in-place mutation of retained tensor before reverse reload drops draft weights.
    store.tensors["w1"].mul_(2.0)

    empty_cache_calls = 0

    def _count_empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    monkeypatch.setattr(torch.cuda, "empty_cache", _count_empty_cache)
    store.declare([d1])
    assert empty_cache_calls == 1
    assert store.generation == 1
    assert set(store.decls) == {"w1"} and set(store.buffers_) == {"w1"} and set(store.tensors) == {"w1"}
    assert store.filled == set()

    # Reverse reload restores clean target weights and canonical content_digest.
    store.load()
    assert store.loads == 2 and store.fills == 2
    assert torch.all(store.tensors["w1"] == 3.0)
    assert store.content_digest == digest_main_before
    unreg()
    store.free()


def test_partial_write_failure_and_refit_source_survive_rollback(tmp_path: Path) -> None:
    ckpt = _save_ckpt(tmp_path / "v2", {"w1": torch.ones(4) * 10, "w2": torch.ones(4) * 20})
    store = WeightStore(TorchEagerPlatform(cuda=False), "", 1234)
    d1, d2 = WeightDecl("w1", (4,), "f32"), WeightDecl("w2", (4,), "f32")
    unreg = store.register(_copy_all)
    store.declare([d1, d2])
    store.load()

    refit = Refit(store)
    refit.prepare({"path": str(ckpt)})
    refit.execute({})
    refit.commit()
    unreg()

    def corrupting_loader(it: Any, params: Any) -> set[str]:
        _ = list(it)
        params["w1"].fill_(-1.0)
        return {"w1", "w2"}

    unreg_bad = store.register(corrupting_loader)
    store.declare([d1, d2, WeightDecl("w_missing", (4,), "f32")])
    with pytest.raises(RuntimeError, match="no weights for"):
        store.load()
    assert store.filled == set()
    unreg_bad()

    unreg_rb = store.register(_copy_all)
    store.declare([d1, d2])
    store.load()
    unreg_rb()
    assert set(store.decls) == {"w1", "w2"} and store.loaded_from == str(ckpt)
    assert torch.all(store.tensors["w1"] == 10.0) and torch.all(store.tensors["w2"] == 20.0)
    store.free()


def test_refit_abort_preserves_canonical_tensor_records(tmp_path: Path) -> None:
    ckpt1 = _save_ckpt(tmp_path / "v1", {"w1": torch.ones(4) * 5.0})
    ckpt2 = _save_ckpt(tmp_path / "v2", {"w1": torch.ones(4) * 9.0})
    store = WeightStore(TorchEagerPlatform(cuda=False), str(ckpt1), 0)
    d1 = WeightDecl("w1", (4,), "f32")
    unreg = store.register(_copy_all)
    store.declare([d1])
    store.load()
    # Keep _content_digest lazy (empty) before Refit.execute().
    assert store._content_digest == ""

    refit = Refit(store)
    refit.prepare({"path": str(ckpt2)})
    refit.execute({})
    refit.abort()

    # Canonical pre-swizzle _tensor_records must survive abort() even when previous _content_digest was "".
    assert set(store._tensor_records) == {"w1"}
    digest_before_swizzle = store.content_digest
    store.tensors["w1"].fill_(-99.0)
    store._content_digest = ""
    assert store.content_digest == digest_before_swizzle
    unreg()
    store.free()


def test_pre_write_fill_failure_preserves_filled(tmp_path: Path) -> None:
    ckpt = _save_ckpt(tmp_path / "v1", {"w1": torch.ones(4) * 3.0})
    store = WeightStore(TorchEagerPlatform(cuda=False), str(ckpt), 0)
    d1 = WeightDecl("w1", (4,), "f32")
    unreg = store.register(_copy_all)
    store.declare([d1])
    store.load()

    with pytest.raises(FileNotFoundError):
        store.fill(str(tmp_path / "does_not_exist"))
    assert store.filled == {"w1"}
    unreg()
    store.free()
