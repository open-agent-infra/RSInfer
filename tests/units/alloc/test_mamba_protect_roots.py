"""Unit tests for alloc.mamba_protect_roots: root GDN state protection & same-prefix L2 linkage."""

from __future__ import annotations

from core.contracts.state import StateDecl
from core.state.alloc.radix import GDN, KV, RadixLedger


def _decls(page: int = 64) -> list[StateDecl]:
    return [
        StateDecl(KV, 0, {"latent": ((page, 16), "u8")}, "request", tokens_per_item=page),
        StateDecl(GDN, 0, {"temporal": ((2, 8, 8), "f32")}, "slot", tokens_per_item=0),
    ]


def _run_prefill_request(ledger: RadixLedger, req_id: int, step: int, prompt: list[int], out_tok: int) -> None:
    admitted = ledger.admit(req_id, prompt, len(prompt), step)
    assert admitted is not None
    res = ledger.reserve(req_id, len(prompt), step)
    assert res is not None
    ledger.retire(step, True)
    ledger.release(req_id, step, [*prompt, out_tok])


def _run_session_tree_workload(protect_roots: bool) -> tuple[int, set[int], list[int]]:
    """Simulate multi-turn session workload: 64 shared session roots + 128 Turn-2 leaf continuations
    under holder.max_slots = 128 and ample KV pages (4096 pages), tracking exact evicted root IDs
    and subsequent root cache misses (which trigger CPU L2 restores on the exact same root prefix)."""
    page = 64
    ledger = RadixLedger(_decls(page), track_interval=page, protect_roots=protect_roots)
    ledger.set_capacity({KV: 4096, GDN: 128})

    # 64 distinct session roots, each 4 pages (256 tokens) + 2 tail tokens so exact 256-token checkpoint is stored.
    roots = {rid: [1000 + rid * 1000 + i for i in range(256)] for rid in range(64)}
    root_key_to_id = {tuple(toks): rid for rid, toks in roots.items()}

    evicted_root_ids: set[int] = set()
    orig_drop_leaf = ledger.tree._drop_leaf
    orig_on_drop_state = ledger._on_drop_state

    def spy_drop_leaf(node, pages, states):  # type: ignore[no-untyped-def]
        toks = tuple(memoryview(node.key).cast("q"))
        if toks in root_key_to_id and node.parent is ledger.tree.root:
            evicted_root_ids.add(root_key_to_id[toks])
        return orig_drop_leaf(node, pages, states)

    def spy_drop_state(node):  # type: ignore[no-untyped-def]
        toks = tuple(memoryview(node.key).cast("q"))
        if toks in root_key_to_id and node.parent is ledger.tree.root:
            evicted_root_ids.add(root_key_to_id[toks])
        return orig_on_drop_state(node)

    ledger.tree._drop_leaf = spy_drop_leaf  # type: ignore[method-assign]
    ledger.tree.on_drop_state = spy_drop_state

    # Phase 1: Warm all 64 roots sequentially.
    req_id = 1
    step = 1
    for rid in range(64):
        prompt = [*roots[rid], 900000 + rid, 900001 + rid]
        _run_prefill_request(ledger, req_id, step, prompt, out_tok=1)
        req_id += 1
        step += 1

    # Phase 2: Run 128 Turn-2 continuations cycling across the 64 roots (c=4 concurrent requests),
    # each appending a unique 140-token suffix (creates a dead leaf GDN checkpoint at 256 + 128 = 384 tokens).
    missed_roots_requiring_l2: list[int] = []
    for batch_idx in range(0, 128, 4):
        batch_reqs: list[tuple[int, int, list[int]]] = []
        for k in range(4):
            cid = batch_idx + k
            rid = (cid * 17 + (cid // 64) * 3) % 64
            suffix = [2000000 + cid * 256 + j for j in range(140)]
            prompt = [*roots[rid], *suffix]
            m = ledger.match(req_id, prompt)
            if m < 256:
                # Root state was evicted from HBM -> must restore this exact root from CPU L2!
                assert rid in evicted_root_ids, f"Root {rid} missed without prior root eviction!"
                missed_roots_requiring_l2.append(rid)
            admitted = ledger.admit(req_id, prompt, len(prompt), step)
            assert admitted is not None
            res = ledger.reserve(req_id, len(prompt), step)
            assert res is not None
            batch_reqs.append((req_id, rid, prompt))
            req_id += 1
        ledger.retire(step, True)
        for r_id, _, prm in batch_reqs:
            ledger.release(r_id, step, [*prm, 2])
        step += 1

    assert ledger.check() == []
    return len(missed_roots_requiring_l2), evicted_root_ids, missed_roots_requiring_l2


def test_mamba_protect_roots_eliminates_leaf_eviction_of_shared_session_roots() -> None:
    # Baseline (protect_roots=False): dead leaf checkpoints evict shared roots and link 100% to same-prefix misses!
    misses_off, evicted_off, missed_list_off = _run_session_tree_workload(protect_roots=False)
    assert misses_off > 0 and len(evicted_off) > 0
    assert set(missed_list_off).issubset(evicted_off)

    # Candidate (protect_roots=True): dead leaf checkpoints below stated roots are evicted first -> 0 root misses!
    misses_on, evicted_on, _ = _run_session_tree_workload(protect_roots=True)
    assert evicted_on == set()
    assert misses_on == 0


def test_mamba_protect_roots_keeps_kv_tombstones_reclaimable_under_kv_pressure() -> None:
    """Leaf tombstones whose GDN state was dropped by evict_states() must still free all KV pages via evict_pages()."""
    page = 64
    ledger = RadixLedger(_decls(page), track_interval=page, protect_roots=True)
    ledger.set_capacity({KV: 32, GDN: 8})

    root = [10 + i for i in range(128)]  # 2 pages (128 tokens)
    _run_prefill_request(ledger, req_id=1, step=1, prompt=[*root, 99], out_tok=100)

    # Add 10 distinct leaves under root so GDN states evict leaves into KV-only tombstones,
    # and KV pages also hit 32-page ceiling and reclaim leaf KV tombstones cleanly without leak!
    for idx in range(2, 12):
        leaf = [*root, *[idx * 1000 + j for j in range(128)], 77]
        _run_prefill_request(ledger, req_id=idx, step=idx, prompt=leaf, out_tok=88)

    # Root prefix and its GDN state remain intact in HBM, and ledger item accounting has zero leaks!
    assert ledger.match(999, [*root, 555]) == 128
    assert ledger.check() == []
