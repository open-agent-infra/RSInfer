"""``ledger@1``: joint admission over every state kind, from #22, or, with ``alloc.radix_cache``
(the default, as SGLang's), the prefix cache of ``radix.py`` (doc/specs/prefix-cache.md).

Each kind's ``Pool`` keeps its own ids; a request is admitted only when every kind has what it
needs, and what one kind gave is given back at once when another refuses (§5.3). No tensors and
no model execution: items are ids the worker's storage units map to memory.

``ledger.domains@1`` is one such ledger per scheduling domain (``sched.domains``), ``ledger@1`` the
first of them: each domain's ranks have stores of their own, so its items and its prefix cache are
its own.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import msgspec

from core.contracts.ledger import Admitted, Reserved
from core.contracts.state import StateDecl

from core.state.pool import Pool
from core.state.radix import RadixLedger


class JointLedger:
    caches = False

    def __init__(self, declarations: Sequence[StateDecl]) -> None:
        grouped: dict[str, list[StateDecl]] = {}
        for declaration in declarations:
            grouped.setdefault(declaration.kind, []).append(declaration)
        if not grouped:
            raise ValueError("the ledger needs at least one state declaration (alloc.states)")
        self.pools = {kind: Pool(decls) for kind, decls in grouped.items()}
        self.ready = False
        self._empty_reserved = Reserved({}, {}, {})

    def prefill_end(self, start: int, end: int, prompt_len: int) -> int:
        return end

    def kv_token_capacity(self) -> tuple[int, int] | None:
        pool = self.pools.get("kv.paged")
        if not self.ready or pool is None:
            return None
        return pool.capacity * pool.page, len(pool.free) * pool.page

    @property
    def align(self) -> int:
        return 1

    @property
    def max_requests(self) -> int | None:
        return None

    def set_capacity(self, items: Mapping[str, int]) -> None:
        if set(items) != set(self.pools):
            raise ValueError(f"capacities for {sorted(items)}, but the declared kinds are {sorted(self.pools)}")
        for kind, count in items.items():
            self.pools[kind].set_capacity(count)
        self.ready = True

    def fits(self, tokens: int) -> bool:
        return self.ready and all(pool.count(tokens) <= pool.capacity for pool in self.pools.values())

    def match(self, request: int, prompt: Sequence[int]) -> int:
        return 0

    def admit(self, request: int, prompt: Sequence[int], tokens: int, step: int) -> Admitted | None:
        given: dict[str, list[int]] = {}
        for kind, pool in self.pools.items():
            admitted = pool.admit(request, [], 0, tokens, step)
            if admitted is None:
                self.cancel(request, step)
                return None
            given[kind] = admitted.items
        return Admitted(0, given)

    def admit_imported(
        self,
        request: int,
        prompt_len: int,
        tokens: int,
        prompt_tokens: Sequence[int] = (),
    ) -> Admitted | None:
        del prompt_tokens
        given: dict[str, list[int]] = {}
        for kind, pool in self.pools.items():
            admitted = pool.admit_imported(request, prompt_len, tokens)
            if admitted is None:
                self.drop_imported(request)
                return None
            given[kind] = admitted.items
        return Admitted(prompt_len, given)

    def drop_imported(self, request: int) -> None:
        for pool in self.pools.values():
            pool.drop_imported(request)

    def reserve(self, request: int, upto: int, step: int, speculative: bool = False) -> Reserved | None:
        """Without a cache, speculation changes nothing here: the pages up to ``upto`` are what a
        speculative step may write, and a position counts pages only."""
        given: dict[str, list[int]] | None = None
        for kind, pool in self.pools.items():
            holding = pool.holdings[request]
            n_need = pool.need(request, upto - holding.position)
            if n_need == 0:
                pool.snapshot(request, upto, step)
                continue
            items = pool.take(request, n_need)
            if items is None:
                self.cancel(request, step)
                return None
            pool.snapshot(request, upto, step)
            if given is None:
                given = {}
            given[kind] = items
        return self._empty_reserved if given is None else Reserved(given, {}, {})

    def items(self, request: int) -> dict[str, list[int]]:
        return {kind: list(pool.holdings[request].items) for kind, pool in self.pools.items()}

    def cancel(self, request: int, step: int) -> None:
        for pool in self.pools.values():
            pool.cancel(request, step)

    def commit(self, request: int, prompt: Sequence[int]) -> None:
        pass

    def restart(self, request: int) -> bool:
        return False  # no request starts from a cache here

    def flush(self) -> None:
        pass

    def release(self, request: int, last_step: int, tokens: Sequence[int] = ()) -> None:
        for pool in self.pools.values():
            pool.release(request, last_step)

    def retire(self, step: int, ran: bool = True, advanced: Mapping[int, int] | None = None) -> None:
        for pool in self.pools.values():
            pool.retire(step, ran)

    def check(self) -> list[str]:
        return [error for pool in self.pools.values() for error in pool.check()]


def check_page_size(declarations: Sequence[StateDecl], page_size: int) -> None:
    """The ledger counts KV pages of the size the worker's store has (``state.kv.page_size``); a
    different size would make it give rows fewer pages than they fill."""
    for d in declarations:
        if d.kind == "kv.paged" and d.tokens_per_item != page_size:
            raise ValueError(f"alloc.states has kv.paged pages of {d.tokens_per_item} tokens, the workers' "
                             f"state.kv.page_size is {page_size}")


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        declarations = msgspec.convert(config["alloc.states"], list[StateDecl])
        check_page_size(declarations, config["state.kv.page_size"])
        if config["alloc.radix_cache"] and config["spec.algorithm"] and \
                config["alloc.mamba_track_interval"] < config["spec.num_draft_tokens"]:
            # A verify step crosses one tracking boundary at most (SGLang's mamba_hook).
            raise ValueError(f"alloc.mamba_track_interval = {config['alloc.mamba_track_interval']} must be at least "
                             f"spec.num_draft_tokens = {config['spec.num_draft_tokens']} (as SGLang's)")
        domains = config["sched.domains"]
        if domains < 1:
            raise ValueError(f"sched.domains = {domains} must be at least 1")

        publisher = ctx.get("events.kv@1")
        if publisher is not None and not getattr(publisher, "enabled", False):
            publisher = None

        tier = ctx.get("ledger.tier@1")
        tier_enabled = bool(tier is not None and getattr(tier, "enabled", False) and not config["holder.sleep"])
        event_namespace = str(getattr(tier, "event_namespace", "")) if tier is not None else ""
        workers_count = len(config["sched.workers"])
        pd_ext = ctx.get("sched.pd@1")
        decode_only = bool(pd_ext is not None and str(pd_ext.role()).strip().lower() == "decode")

        def ledger(domain: int) -> Any:
            if config["alloc.radix_cache"]:
                if tier_enabled:
                    assert tier is not None
                    return tier.make_ledger(
                        domain,
                        declarations,
                        domains=domains,
                        workers_count=workers_count,
                        radix_cache=bool(config["alloc.radix_cache"]),
                        track_interval=config["alloc.mamba_track_interval"],
                        max_states_per_path=config["alloc.mamba_max_states_per_path"],
                        protect_roots=bool(config["alloc.mamba_protect_roots"]),
                        replay_tokens=config["alloc.prefix_replay_tokens"],
                        publisher=publisher,
                        decode_only=decode_only,
                    )
                return RadixLedger(
                    declarations,
                    track_interval=config["alloc.mamba_track_interval"],
                    max_states_per_path=config["alloc.mamba_max_states_per_path"],
                    protect_roots=bool(config["alloc.mamba_protect_roots"]),
                    replay_tokens=config["alloc.prefix_replay_tokens"],
                    publisher=publisher,
                    domain_rank=domain,
                    event_namespace=event_namespace,
                    decode_only=decode_only,
                )
            if tier_enabled:
                raise ValueError("HiCache requires alloc.radix_cache")
            return JointLedger(declarations)

        # One ledger per scheduling domain: a domain's ranks hold its requests' items, and what one
        # domain's prefix cache keeps is on its own ranks only.
        ledgers: list[Any] = []
        try:
            for domain in range(domains):
                ledgers.append(ledger(domain))
        except Exception:
            for led in ledgers:
                close_fn = getattr(led, "close", None)
                if callable(close_fn):
                    close_fn()
            raise
        for led in ledgers:
            close_fn = getattr(led, "close", None)
            if callable(close_fn):
                ctx.effect(lambda close=close_fn: close, label="tiered ledger control clients")

        def set_max_states_per_path(value: Any) -> None:
            cap = int(value)
            if cap == 0 or cap < -1:
                raise ValueError("alloc.mamba_max_states_per_path must be -1 (no limit) or positive")
            for led in ledgers:
                setter = getattr(led, "set_max_states_per_path", None)
                if callable(setter):
                    setter(cap)

        def set_protect_roots(value: Any) -> None:
            flag = bool(value)
            for led in ledgers:
                setter = getattr(led, "set_protect_roots", None)
                if callable(setter):
                    setter(flag)

        ctx.on_config("alloc.mamba_max_states_per_path", set_max_states_per_path)
        ctx.on_config("alloc.mamba_protect_roots", set_protect_roots)
        ctx.provide("ledger@1", ledgers[0])
        ctx.provide("ledger.domains@1", ledgers)
