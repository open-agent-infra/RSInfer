"""``frontend.http``'s ``drain`` action, the engine's gate for changes (doc/specs/empty-apply.md):
while a change runs, new requests are turned away with 503 and ``Retry-After``; the change hears
how many are open."""

from __future__ import annotations

import json
from collections.abc import Generator
from typing import Any

import httpx
import pytest

from tests.units.frontend.support import Frontend, ScriptScheduler, wait_empty


@pytest.fixture
def front() -> Generator[tuple[Frontend, ScriptScheduler]]:
    scheduler = ScriptScheduler()
    f = Frontend(scheduler)
    try:
        yield f, scheduler
    finally:
        f.close()
        scheduler.close()


def gate(f: Frontend) -> Any:
    handler = f.runtime.action_handler("frontend.http", "drain")
    assert handler is not None
    return handler


def complete(client: httpx.Client) -> httpx.Response:
    return client.post("/v1/completions", json={"model": "toy", "prompt": "hi", "max_tokens": 3})


def test_a_closed_gate_turns_new_requests_away_until_the_change_ends(front: tuple[Frontend, ScriptScheduler]) -> None:
    f, _ = front
    g = gate(f)
    with httpx.Client(base_url=f.url, timeout=10) as client:
        assert complete(client).status_code == 200
        g.start_drain({"mode": "wait"})
        assert g.drained()
        r = complete(client)
        assert r.status_code == 503 and r.headers["retry-after"] == "1"
        assert "being changed" in r.json()["error"]["message"]
        g.commit()
        assert complete(client).status_code == 200


def test_the_change_sees_the_open_requests_refuse_fails_and_wait_waits(front: tuple[Frontend, ScriptScheduler]) -> None:
    f, scheduler = front
    scheduler.hold = True  # requests stay open: the scheduler sends nothing
    g = gate(f)
    with httpx.Client(base_url=f.url, timeout=10) as client:
        with client.stream("POST", "/v1/completions", json={"model": "toy", "prompt": "wait", "stream": True}) as s:
            uid = int(s.headers["x-request-id"])
            scheduler.new.get(timeout=2)
            with pytest.raises(RuntimeError, match=r"the frontend has 1 open request.*--wait-empty.*--force"):
                g.start_drain({"mode": "refuse"})
            g.abort()
            g.start_drain({"mode": "wait"})
            assert not g.drained()
            with pytest.raises(TimeoutError, match=r"still has 1 open request.*nothing was ended"):
                g.drain_deadline()
            assert client.delete(f"/v1/requests/{uid}").json()["cancelled"]
            frames = [line[6:] for line in s.iter_lines() if line.startswith("data: ")]
            assert json.loads(frames[0])["engine_finish_reason"] == "abort"
        wait_empty(f.server.manager)
        assert g.drained()
        g.abort()
        scheduler.hold = False
        assert complete(client).status_code == 200


def test_a_frontend_built_while_its_process_is_paused_stays_closed_until_it_resumes() -> None:
    """A change's Execute that reloads ``frontend.http`` builds a new instance: the drain closed the
    old one, and the new one must not take requests before the change committed or was undone
    (Codex, #42). Its HTTP thread serves even though the process is paused."""
    scheduler = ScriptScheduler()
    f = Frontend(scheduler, paused=True)
    try:
        with httpx.Client(base_url=f.url, timeout=10) as client:
            r = complete(client)
            assert r.status_code == 503 and r.headers["retry-after"] == "1"
            f.control.paused = False  # the change ended: the process resumes
            assert complete(client).status_code == 200
            f.control.paused = True  # a later pause, of a change that does not reload it, leaves it open
            assert complete(client).status_code == 200
    finally:
        f.close()
        scheduler.close()


@pytest.mark.covers(edges=("ctrl",), kinds=("logic", "framework"))
def test_a_retained_frontend_stays_closed_after_local_commit_or_abort_until_resume() -> None:
    """When a draining change retains ``frontend.http`` in place, ``Gate.commit()`` and ``Gate.abort()``
    run while ``control.paused`` is still true, before global ``Resume`` (or while frozen after a peer
    commit failure). The gate must stay closed until the process actually resumes, yet a subsequent
    live-only pause after ``Resume`` (even with zero intervening HTTP requests) must stay open."""
    scheduler = ScriptScheduler()
    f = Frontend(scheduler, paused=False)
    try:
        g = gate(f)
        with httpx.Client(base_url=f.url, timeout=10) as client:
            assert complete(client).status_code == 200

            # Drain -> Pause -> local Commit (still paused before Resume): must reject with 503.
            g.start_drain({"mode": "wait"})
            assert g.drained()
            f.control.paused = True
            g.commit()
            r = complete(client)
            assert r.status_code == 503 and r.headers["retry-after"] == "1"

            # Global Resume clears paused, then an immediate live-only pause happens with NO request
            # in between: the live-only pause must still serve 200.
            f.control.paused = False
            f.control.paused = True
            assert complete(client).status_code == 200
            f.control.paused = False
            assert complete(client).status_code == 200

            # Drain -> Pause -> local Abort (still paused before Resume): must also reject until Resume,
            # and an immediate live-only pause after Resume with zero intervening requests must serve 200.
            g.start_drain({"mode": "wait"})
            f.control.paused = True
            g.abort()
            r_abort = complete(client)
            assert r_abort.status_code == 503 and r_abort.headers["retry-after"] == "1"
            f.control.paused = False
            f.control.paused = True
            assert complete(client).status_code == 200
            f.control.paused = False

            # Drain aborted before Pause (paused is false), followed by an undrained pause with no
            # intervening request, must stay open.
            g.start_drain({"mode": "wait"})
            g.abort()
            f.control.paused = True
            assert complete(client).status_code == 200
    finally:
        f.close()
        scheduler.close()


@pytest.mark.covers(edges=("ctrl",), kinds=("logic",))
def test_callback_only_frontend_manager_clears_idle_pause_latch_without_stale_reopen() -> None:
    """Callback-only ``FrontendManager`` callers (without ``resume_seq``) clear an idle post-resume
    latch via episode-scoped ``_PauseLatch`` objects that cannot clobber a newer drain episode."""
    import asyncio
    from types import SimpleNamespace

    from frontend.detok.unit import Detokenizer
    from frontend.http.api import FrontendManager, Gate
    from tests.units.frontend.support import ByteTokenizer

    state = {"paused": False}
    channel: Any = SimpleNamespace(incarnation=0, start=lambda: asyncio.sleep(0), close=lambda: asyncio.sleep(0),
                                   receive=lambda: asyncio.sleep(3600), send=lambda _r: asyncio.sleep(0, result=0))
    tok = ByteTokenizer()
    m = FrontendManager("toy", tok, Detokenizer(tok), channel, lambda: "v1",
                        response_timeout_s=0.08, paused=lambda: state["paused"])
    g = Gate(m)

    # Drain -> Pause -> Commit -> Resume -> watchdog tick while idle -> live-only Pause stays open.
    g.start_drain({"mode": "wait"})
    state["paused"] = True
    g.commit()
    assert m.closed()
    old_latch = m._paused_latch
    state["paused"] = False

    async def one_watchdog_tick() -> None:
        task = asyncio.create_task(m._watchdog())
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(one_watchdog_tick())
    state["paused"] = True
    assert not m.closed()

    # A stale write to ``old_latch`` after a new drain episode cannot reopen the new latch.
    g.start_drain({"mode": "wait"})
    g.commit()
    assert m.closed() and m._paused_latch is not old_latch
    old_latch.active = False
    assert m.closed()


def test_a_request_a_change_ended_is_a_503_however_the_drains_were_ordered() -> None:
    """The scheduler may end it before this frontend closed its gate (Codex, #42): the error itself
    says it was the change's doing, and the client is told to retry."""
    from core.contracts.requests import ENDED_BY_CHANGE

    scheduler = ScriptScheduler(refuse=ENDED_BY_CHANGE)
    f = Frontend(scheduler)
    try:
        with httpx.Client(base_url=f.url, timeout=10) as client:
            r = complete(client)  # the gate is open: only the scheduler saw the change
            assert r.status_code == 503 and r.headers["retry-after"] == "1"
            assert r.json()["error"]["type"] == "server_error"
    finally:
        f.close()
        scheduler.close()
