"""Boundary tests for RadixLedger intermediate chunk checkpoints under alloc.mamba_protect_roots.

Covers the 3 chunked-prefill / intermediate-checkpoint boundaries:
1. Another request hits the exact intermediate chunk prefix (`node_128`).
2. Eviction fires while a chunked-prefill request is still in-flight.
3. Multiple branched requests share an intermediate checkpoint (`len(children) >= 2`).
"""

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


def test_other_request_hits_intermediate_chunk_prefix() -> None:
    """Another request arriving with the exact intermediate chunk prefix reuses its GDN state if resident,
    or falls back to 0 GDN hit if the intermediate checkpoint's GDN state was evicted to a KV tombstone."""
    page = 64
    ledger = RadixLedger(_decls(page), track_interval=page, protect_roots=True)
    ledger.set_capacity({KV: 128, GDN: 16})

    prefix_128 = [100 + i for i in range(128)]
    prompt_1 = [*prefix_128, *[2000 + i for i in range(130)]]  # 258 tokens -> 2 chunks: 128, 258

    # Chunk 1: [0, 128) -> commit inserts intermediate checkpoint node_128
    assert ledger.admit(1, prompt_1, 128, step=1) is not None
    assert ledger.reserve(1, 128, step=1) is not None
    ledger.retire(1, True)
    ledger.commit(1, prompt_1)

    # Chunk 2: [128, 258) -> creates root-end checkpoint node_256 under node_128
    assert ledger.reserve(1, len(prompt_1), step=2) is not None
    ledger.retire(2, True)
    ledger.release(1, 2, [*prompt_1, 999])

    # Case A: Intermediate checkpoint node_128 still has GDN state -> Req 2 hits 128 tokens directly.
    prompt_2 = [*prefix_128, *[3000 + i for i in range(70)]]
    assert ledger.match(2, prompt_2) == 128
    _run_prefill_request(ledger, req_id=2, step=3, prompt=prompt_2, out_tok=888)

    # Case B: Simulate intermediate checkpoint GDN state being evicted to a KV tombstone while
    # leaf/end checkpoints remain -> Req 3 can no longer reuse GDN state at 128 (match drops to 0).
    node_128 = ledger.tree.match(prefix_128).node
    assert node_128.depth == 128 and node_128.state is not None
    dropped_state = node_128.state
    node_128.state = None
    ledger.free[GDN].extend([dropped_state])
    ledger.tree.version += 1

    prompt_3 = [*prefix_128, *[4000 + i for i in range(70)]]
    assert ledger.match(3, prompt_3) == 0
    _run_prefill_request(ledger, req_id=3, step=4, prompt=prompt_3, out_tok=777)
    assert ledger.check() == []


def test_eviction_during_inflight_chunked_prefill() -> None:
    """Triggering GDN eviction while a chunked-prefill request is in-flight between chunk 1 and chunk 2
    must preserve the in-flight request's slots/pages and any locked intermediate prefix, with 0 leaks."""
    page = 64
    ledger = RadixLedger(_decls(page), track_interval=page, protect_roots=True)
    # 10 GDN slots = max_requests 2 (5 slots per in-flight request: 1 run + 4 track).
    ledger.set_capacity({KV: 64, GDN: 10})

    prefix_128 = [500 + i for i in range(128)]
    prompt_1 = [*prefix_128, *[6000 + i for i in range(130)]]

    # Request 1 completes chunk 1 (commit creates node_128) and remains in-flight.
    assert ledger.admit(1, prompt_1, 128, step=1) is not None
    assert ledger.reserve(1, 128, step=1) is not None
    ledger.retire(1, True)
    ledger.commit(1, prompt_1)

    # Pin intermediate checkpoint node_128 (simulating async backup or active consumer lock)
    pinned = ledger.pin_checkpoint(prefix_128)
    assert pinned is not None
    pinned_node, _ = pinned
    assert pinned_node.state_lock > 0

    # Request 2 runs while Request 1 is still in-flight, forcing GDN slot pressure.
    prompt_2 = [7000 + i for i in range(130)]
    assert ledger.admit(2, prompt_2, 130, step=2) is not None
    assert ledger.reserve(2, 130, step=2) is not None
    ledger.retire(2, True)
    ledger.release(2, 2, [*prompt_2, 111])

    # Explicit eviction while Request 1 is still in-flight and node_128 is locked:
    # node_128 must not be evicted while locked; Request 2's unlocked leaf state is evicted.
    ev_pages, ev_states = ledger.tree.evict_states(1)
    ledger.free[KV].extend(ev_pages)
    ledger.free[GDN].extend(ev_states)
    assert pinned_node.state is not None

    # Unpin node_128 and finish Request 1's chunk 2 cleanly.
    ledger.unpin_checkpoint(pinned_node)
    assert ledger.reserve(1, len(prompt_1), step=3) is not None
    ledger.retire(3, True)
    ledger.release(1, 3, [*prompt_1, 222])
    assert ledger.check() == []


def test_branched_requests_sharing_intermediate_checkpoint() -> None:
    """Multiple branched continuations sharing an intermediate checkpoint (`len(children) >= 2`):
    dead leaf states are evicted before the shared intermediate node, and all slots/pages stay balanced."""
    page = 64
    ledger = RadixLedger(_decls(page), track_interval=page, protect_roots=True)
    ledger.set_capacity({KV: 128, GDN: 10})

    shared_128 = [900 + i for i in range(128)]

    # Req 1: 2-chunk prefill creates shared intermediate node_128 and leaf branch A (256).
    prompt_a = [*shared_128, *[10000 + i for i in range(130)]]
    assert ledger.admit(1, prompt_a, 128, step=1) is not None
    assert ledger.reserve(1, 128, step=1) is not None
    ledger.retire(1, True)
    ledger.commit(1, prompt_a)
    assert ledger.reserve(1, len(prompt_a), step=2) is not None
    ledger.retire(2, True)
    ledger.release(1, 2, [*prompt_a, 1])

    # Req 2: hits shared_128 and creates branch B (256) under node_128 -> node_128 has 2 children.
    prompt_b = [*shared_128, *[20000 + i for i in range(130)]]
    assert ledger.match(2, prompt_b) == 128
    _run_prefill_request(ledger, req_id=2, step=3, prompt=prompt_b, out_tok=2)

    node_128 = ledger.tree.match(shared_128).node
    assert node_128.depth == 128 and len(node_128.children) == 2 and node_128.state is not None

    # Trigger GDN eviction under pressure (Req 3 on unrelated prefix + Req 4 hitting shared_128).
    unrelated = [30000 + i for i in range(130)]
    _run_prefill_request(ledger, req_id=3, step=4, prompt=unrelated, out_tok=3)

    # Shared intermediate node_128 (has children, tier 2) must survive leaf eviction (tier 0/1).
    assert node_128.state is not None
    prompt_c = [*shared_128, *[40000 + i for i in range(70)]]
    assert ledger.match(4, prompt_c) == 128
    _run_prefill_request(ledger, req_id=4, step=5, prompt=prompt_c, out_tok=4)
    assert ledger.check() == []


def test_two_chunk_64_root_warmup_reclaims_chunk_only_midpoints_and_records_subroot_tradeoff() -> None:
    """When 64 roots each warm in 2 prefill chunks (creating 64 chunk_only midpoints + 64 root tips = 128 states)
    under GDN capacity 128:
    - Superseded linear `chunk_only` midpoints (Tier 0) are evicted first so ALL 64/64 root tips stay in HBM (0 root misses);
    - Trade-off explicitly recorded: evicted `chunk_only` midpoints become KV tombstones whose HBM GDN `match()`
      is 0 for unexpected sub-root queries (requiring HBM recompute unless restored from CPU L2)."""
    page = 64
    ledger = RadixLedger(_decls(page), track_interval=page, protect_roots=True)
    ledger.set_capacity({KV: 4096, GDN: 128})

    roots = {rid: [1000 + rid * 1000 + i for i in range(256)] for rid in range(64)}
    req_id = 1
    step = 1
    # Phase 1: Warm all 64 roots in TWO chunks each ([0..128) via commit() + [128..258) via release())
    for rid in range(64):
        prompt = [*roots[rid], 900000 + rid, 900001 + rid]
        assert ledger.admit(req_id, prompt, 128, step) is not None
        assert ledger.reserve(req_id, 128, step) is not None
        ledger.retire(step, True)
        ledger.commit(req_id, prompt)
        step += 1
        assert ledger.reserve(req_id, len(prompt), step) is not None
        ledger.retire(step, True)
        ledger.release(req_id, step, [*prompt, 1])
        req_id += 1
        step += 1

    # Every single one of the 64 full roots (256 tokens) must remain resident in HBM!
    full_root_hits = sum(1 for rid in range(64) if ledger.match(10000 + rid, [*roots[rid], 555]) == 256)
    assert full_root_hits == 64

    # At least the earliest roots had their superseded 128-token `chunk_only` midpoint evicted to KV tombstones,
    # so an unexpected sub-root query at 128 tokens sees HBM GDN match == 0 while KV match remains 128.
    subroot_gdn_zeros = sum(1 for rid in range(64) if ledger.match(20000 + rid, [*roots[rid][:128], 777]) == 0)
    assert subroot_gdn_zeros > 0
    assert ledger.tree.kv_match_len(roots[0][:128]) == 128

    # Phase 2: Run 128 Turn-2 continuations at c=4 across all 64 roots -> 0 root misses!
    root_misses = 0
    for batch_idx in range(0, 128, 4):
        batch_reqs: list[tuple[int, list[int]]] = []
        for k in range(4):
            cid = batch_idx + k
            rid = (cid * 17 + (cid // 64) * 3) % 64
            prompt = [*roots[rid], *[2000000 + cid * 256 + j for j in range(140)]]
            if ledger.match(req_id, prompt) < 256:
                root_misses += 1
            assert ledger.admit(req_id, prompt, len(prompt), step) is not None
            assert ledger.reserve(req_id, len(prompt), step) is not None
            batch_reqs.append((req_id, prompt))
            req_id += 1
        ledger.retire(step, True)
        for r_id, prm in batch_reqs:
            ledger.release(r_id, step, [*prm, 2])
        step += 1

    assert root_misses == 0
    assert ledger.check() == []
