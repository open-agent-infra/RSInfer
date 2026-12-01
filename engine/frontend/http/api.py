# Copyright (c) 2026 sgl-project
"""Adapted from mini-sglang/server/api_server.py (9a91cfa, MIT).

See ../LICENSE.mini-sglang. Retains FrontendManager's per-request ack/event maps,
listener, wait_for_ack and StreamingResponse cancellation flow. Changes are the
rsinfer record channel, instance-owned app/lifespan, identity metadata, actual
finish reasons and token counts, and disconnect/stop cleanup.

The frontend is the gate of the engine for changes (doc/specs/empty-apply.md): while one runs it
takes no new requests (503 with ``Retry-After``), and ``Gate`` tells the change how many are open.
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import os
import secrets
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import anyio
import msgspec
import zmq
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

try:
    import orjson as _orjson  # pyright: ignore[reportMissingImports]
except Exception:  # noqa: BLE001
    _orjson = None

_ONE_I64 = b"\x01\x00\x00\x00\x00\x00\x00\x00"
_JSON_ENC = msgspec.json.Encoder()


def _pack_and_check_tokens(prompt: list[int], vocab_size: int) -> bytes:
    from array import array

    if vocab_size and prompt and (min(prompt) < 0 or max(prompt) >= vocab_size):
        raise ValueError("token ID is outside the vocabulary")
    return array("q", prompt).tobytes()

from core.contracts.columns import Column
from core.contracts.pd import PDCommand, PDExportMeta, PDHandoff, PDImportMeta, PDReply, PDRequest
from core.contracts.requests import ENDED_BY_CHANGE, AbortRequest, FinishReason, NewRequest, Requests, TokenEvents
from core.contracts.sampling import SamplingParams
from frontend.interfaces import Detokenizer, Message, TextStream, Tokenizer
from frontend.transport import Channel

CLOSED = "the engine is being changed; retry shortly"
"""Why a request is turned away while a change empties the engine."""
RETRY_AFTER_S = 1
MAX_STRUCTURAL_TAG_BYTES = 32 << 10
HINT = ("A change applies to an empty engine. Run the same apply with --wait-empty [SECONDS] to take no new "
        "requests and apply once these ended (3600 s at most by default), or with --force to end them now with "
        "an error and apply.")


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class OpenAICompletionRequest(BaseModel):
    model: str
    prompt: str | None = None
    prompt_token_ids: list[int] | None = None
    stop_token_ids: list[int] = Field(default_factory=list)
    messages: list[ChatMessage] | None = None
    max_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    top_k: int = Field(default=-1, ge=-1, lt=2**31)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    n: int = 1
    stream: bool = False
    stop: str | list[str] = Field(default_factory=list)
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    ignore_eos: bool = False
    seed: int | None = Field(default=None, ge=-(2**63), lt=2**63)
    request_id: str | None = None
    structural_tag: dict[str, Any] | str | None = None
    pd_export: dict[str, Any] | None = None
    pd_import: dict[str, Any] | None = None
    bootstrap_room: str | int | None = None
    bootstrap_host: str | None = None
    bootstrap_port: int | None = None
    disagg: dict[str, Any] | None = None
    skip_detokenize: bool = False
    stream_interval_ms: float = Field(default=0.0, ge=0.0, le=5000.0)


class _FastChatMessage(msgspec.Struct):
    role: Literal["system", "user", "assistant"]
    content: str


class _FastCompletionBody(msgspec.Struct, omit_defaults=True):
    """C-speed msgspec decoder for /v1/completions and /v1/chat/completions."""

    model: str
    prompt: str | None = None
    prompt_token_ids: list[int] | None = None
    stop_token_ids: list[int] = msgspec.field(default_factory=list)
    messages: list[_FastChatMessage] | None = None
    max_tokens: int = 16
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    n: int = 1
    stream: bool = False
    stop: str | list[str] = msgspec.field(default_factory=list)
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    ignore_eos: bool = False
    seed: int | None = None
    request_id: str | None = None
    structural_tag: dict[str, Any] | str | None = None
    pd_export: dict[str, Any] | None = None
    pd_import: dict[str, Any] | None = None
    bootstrap_room: str | int | None = None
    bootstrap_host: str | None = None
    bootstrap_port: int | None = None
    disagg: dict[str, Any] | None = None
    skip_detokenize: bool = False
    stream_interval_ms: float = 0.0


_FAST_COMPLETION_DEC = msgspec.json.Decoder(_FastCompletionBody)


def _fast_body_to_request(fast: _FastCompletionBody) -> OpenAICompletionRequest | None:
    if (
        fast.max_tokens >= 1
        and fast.temperature >= 0.0
        and math.isfinite(fast.temperature)
        and -1 <= fast.top_k < 2**31
        and 0.0 < fast.top_p <= 1.0
        and math.isfinite(fast.top_p)
        and (fast.seed is None or (-(2**63) <= fast.seed < 2**63))
        and 0.0 <= fast.stream_interval_ms <= 5000.0
        and math.isfinite(fast.stream_interval_ms)
    ):
        chat_msgs = (
            [ChatMessage.model_construct(role=m.role, content=m.content) for m in fast.messages]
            if fast.messages is not None
            else None
        )
        return OpenAICompletionRequest.model_construct(
            model=fast.model, prompt=fast.prompt, prompt_token_ids=fast.prompt_token_ids,
            stop_token_ids=fast.stop_token_ids, messages=chat_msgs, max_tokens=fast.max_tokens,
            temperature=fast.temperature, top_k=fast.top_k, top_p=fast.top_p, n=fast.n,
            stream=fast.stream, stop=fast.stop, presence_penalty=fast.presence_penalty,
            frequency_penalty=fast.frequency_penalty, ignore_eos=fast.ignore_eos, seed=fast.seed,
            request_id=fast.request_id, structural_tag=fast.structural_tag, pd_export=fast.pd_export,
            pd_import=fast.pd_import, bootstrap_room=fast.bootstrap_room,
            bootstrap_host=fast.bootstrap_host, bootstrap_port=fast.bootstrap_port, disagg=fast.disagg,
            skip_detokenize=fast.skip_detokenize, stream_interval_ms=fast.stream_interval_ms,
        )
    return None


def validate_dict_fast_or_pydantic(body: dict[str, Any]) -> OpenAICompletionRequest:
    try:
        fast = msgspec.convert(body, _FastCompletionBody)
        req = _fast_body_to_request(fast)
        if req is not None:
            return req
    except Exception:  # noqa: BLE001
        pass
    return OpenAICompletionRequest.model_validate(body)


class TokenizeRequest(BaseModel):
    prompt: str | None = None
    messages: list[ChatMessage] | None = None


@dataclass
class UserReply:
    uid: int
    incremental_output: str
    finished: bool
    reason: FinishReason | None = None
    error: str | None = None
    error_status: int = 503
    token_ids: list[int] = field(default_factory=list)
    pd_handoff: PDHandoff | None = None
    cached_tokens: int | None = None


@dataclass
class RequestState:
    decoder: TextStream | None
    prompt_tokens: int
    identity: str
    completion_tokens: int = 0
    cached_tokens: int = 0
    cached_reported: bool = False
    pd_handoff: PDHandoff | None = None
    identities: list[str] = field(default_factory=list[str])
    last_epoch: int = -1
    finished: bool = False
    abort_sent: bool = False
    incarnation: int | None = None
    """The scheduler instance it was sent to; ``None`` until it was."""
    last_active: float = field(default_factory=time.monotonic)


class FrontendManager:
    def __init__(self, model: str, tokenizer: Tokenizer, detokenizer: Detokenizer, channel: Channel,
                 identity: Callable[[], str], *, max_tokens: int = 4096, max_requests: int = 1024,
                 response_timeout_s: float = 120.0, paused: Callable[[], bool] = lambda: False,
                 compile_tag: Callable[[str], object] | None = None,
                 pd_role: Callable[[], str] = lambda: "none",
                 pd_status_endpoints: Callable[[], list[str]] = lambda: [],
                 min_stream_interval_ms: Callable[[], float] = lambda: 0.0) -> None:
        self.model, self.tokenizer, self.detokenizer, self.channel = model, tokenizer, detokenizer, channel
        self._model_json = json.dumps(model, ensure_ascii=False)
        self.identity, self.max_tokens, self.max_requests = identity, max_tokens, max_requests
        self.response_timeout_s = response_timeout_s
        self.compile_tag = compile_tag
        self.pd_role = pd_role
        self.pd_status_endpoints = pd_status_endpoints
        self.min_stream_interval_ms = min_stream_interval_ms
        self.uid_counter = secrets.randbits(30) << 32
        self.ack_map: dict[int, list[UserReply]] = {}
        self.event_map: dict[int, asyncio.Event] = {}
        self.states: dict[int, RequestState] = {}
        self.listener: asyncio.Task[None] | None = None
        self.watchdog: asyncio.Task[None] | None = None
        self._now_sec: int = int(time.time())
        self.failure: str | None = None
        """The token stream broke for good (two schedulers writing at once); a reload fixes it."""
        self.engine_fault: str | None = None
        self.engine_fault_identity: str = ""
        self.incarnation = 0
        self.gate: str | None = None
        """Closed (the change's mode) while a change empties the engine: new requests are turned away."""
        self.paused = paused
        self.built_paused = paused()
        """Built while its process was paused: by a change's Execute, which reloads this unit (or at
        start). The drain closed the instance this one replaces; this one stays closed until the
        process resumes, after the change committed or was undone (Codex, #42)."""
        self.entering = 0
        """Requests between the gate and ``states``: a change that closes the gate waits for them too."""
        self._staged_new: list[tuple[NewRequest, asyncio.Future[int | None]]] = []
        self._stage_ready = asyncio.Event()
        self._stage_flushing = False
        self.ipc_path: str | None = None

    def open_requests(self) -> int:
        return len(self.states) + self.entering

    def closed(self) -> bool:
        if self.built_paused and not self.paused():
            self.built_paused = False  # resumed once: later pauses are of changes that keep it
        return self.gate is not None or self.built_paused

    async def start(self) -> None:
        gc.set_threshold(100_000, 50, 50)
        self._now_sec = int(time.time())
        await self.channel.start()
        self.listener = asyncio.create_task(self.listen())
        self.watchdog = asyncio.create_task(self._watchdog())

    async def shutdown(self) -> None:
        for uid in list(self.states):
            with suppress(Exception):
                await self.abort_user(uid, "frontend unloaded")
        for task in (self.watchdog, self.listener):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        await self.channel.close()

    async def _watchdog(self) -> None:
        while True:
            limit = self.response_timeout_s
            await asyncio.sleep(min(0.25, max(0.02, limit * 0.25)))
            now = time.monotonic()
            self._now_sec = int(time.time())
            for uid, state in list(self.states.items()):
                if not state.finished and now - state.last_active >= limit:
                    state.finished = True
                    with suppress(Exception):
                        await self._send_abort(uid, state, "scheduler response timed out")
                    self._ack(UserReply(uid, "", True, error="scheduler response timed out"))

    def _ack(self, reply: UserReply) -> None:
        if reply.uid in self.ack_map:
            self.ack_map[reply.uid].append(reply)
            self.event_map[reply.uid].set()

    def _lost(self, uid: int, state: RequestState) -> None:
        state.finished = True
        self._ack(UserReply(uid, "", True, error="the scheduler was replaced; this request was lost"))

    def _end_replaced(self) -> None:
        """A new scheduler instance knows nothing of the requests sent to an earlier one. Scans
        only when the instance changed; a request not sent yet has no instance and stays."""
        if self.channel.incarnation == self.incarnation:
            return
        self.incarnation = self.channel.incarnation
        for uid, state in self.states.items():
            if not state.finished and state.incarnation is not None and state.incarnation < self.incarnation:
                self._lost(uid, state)

    async def listen(self) -> None:
        try:
            while True:
                epoch, events = await self.channel.receive()
                self._end_replaced()
                await self.deliver(epoch, events)
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.failure = str(exc)
            for uid, state in self.states.items():
                if not state.finished:
                    state.finished = True
                    self._ack(UserReply(uid, "", True, error=self.failure))

    async def deliver(self, epoch: int, events: TokenEvents) -> None:
        ids = cast(list[int], events.requests.values().tolist()) if events.requests.dtype in ("i32", "i64") else [int(x) for x in events.requests.values()]
        offsets = cast(list[int], events.offsets.values().tolist()) if events.offsets.dtype in ("i32", "i64") else [int(x) for x in events.offsets.values()]
        tokens = cast(list[int], events.tokens.values().tolist()) if events.tokens.dtype in ("i32", "i64") else [int(x) for x in events.tokens.values()]
        if len(offsets) != len(ids) + 1 or offsets[0] != 0 or offsets[-1] != len(tokens) \
                or any(a > b for a, b in zip(offsets, offsets[1:])):
            raise ValueError("malformed TokenEvents offsets")
        now_mono = time.monotonic()
        self._now_sec = int(time.time())
        pieces = {uid: tokens[offsets[i]:offsets[i + 1]] for i, uid in enumerate(ids)}
        for uid in events.finished:
            pieces.setdefault(uid, [])
        for uid in events.errors:
            pieces.setdefault(uid, [])
        for uid, new_tokens in pieces.items():
            state = self.states.get(uid)
            if state is None or state.finished:
                continue
            state.last_active = now_mono
            if uid in events.errors:
                state.finished = True
                # A change forcing the engine empty ended it: the server's doing, retry later (Devin, #42).
                # Known by the error itself: the scheduler may see the change before this frontend (Codex).
                err = events.errors[uid]
                if err.startswith("the engine stopped serving"):
                    self.engine_fault = err
                    self.engine_fault_identity = events.identity
                    status = 503
                else:
                    status = 503 if err == ENDED_BY_CHANGE else 400
                self._ack(UserReply(uid, "", True, error=err, error_status=status))
                continue
            if self.engine_fault is not None and events.identity != self.engine_fault_identity:
                self.engine_fault = None
                self.engine_fault_identity = ""
            state.last_epoch = epoch
            if events.identity not in state.identities:
                state.identities.append(events.identity)
            if uid in events.cached_prefix_tokens:
                state.cached_tokens = events.cached_prefix_tokens[uid]
            if uid in events.cached_tokens:
                state.cached_tokens = int(events.cached_tokens[uid])
            reason = events.finished.get(uid)
            cached_out: int | None = None
            if not state.cached_reported and (
                new_tokens
                or reason is not None
                or uid in events.cached_prefix_tokens
                or uid in events.cached_tokens
            ):
                cached_out = state.cached_tokens
                state.cached_reported = True
            state.completion_tokens += len(new_tokens)
            handoff = events.pd_handoffs.get(uid)
            if handoff is not None:
                state.pd_handoff = handoff
            if state.decoder is not None:
                piece = state.decoder.push(new_tokens, final=reason is not None)
                text = piece.text
                if piece.stopped:
                    reason = "stop"
                    await self._send_abort(uid, state, "stop string matched")
            else:
                text = ""
            state.finished = reason is not None
            self._ack(UserReply(uid, text, state.finished, reason, token_ids=new_tokens,
                                pd_handoff=handoff if handoff is not None else (state.pd_handoff if state.finished else None),
                                cached_tokens=cached_out))

    async def submit(self, request: OpenAICompletionRequest, *, chat: bool) -> int:
        self.entering += 1  # before the gate: a change closing it now still sees this request
        try:
            if self.closed():
                raise HTTPException(503, CLOSED, headers={"Retry-After": str(RETRY_AFTER_S)})
            return await self._submit(request, chat=chat)
        finally:
            self.entering -= 1
            if self._stage_flushing and len(self._staged_new) >= self.entering:
                self._stage_ready.set()

    async def _send_staged(self, batch: list[tuple[NewRequest, asyncio.Future[int | None]]]) -> None:
        max_prompt_bytes = 3 * 1024 * 1024
        if len(batch) > 1 and sum(len(item.prompt.data) for item, _ in batch) > max_prompt_bytes:
            chunk: list[tuple[NewRequest, asyncio.Future[int | None]]] = []
            chunk_bytes = 0
            for pair in batch:
                nbytes = len(pair[0].prompt.data)
                if chunk and chunk_bytes + nbytes > max_prompt_bytes:
                    await self._send_staged(chunk)
                    chunk = []
                    chunk_bytes = 0
                chunk.append(pair)
                chunk_bytes += nbytes
            if chunk:
                await self._send_staged(chunk)
            return
        try:
            sent = await self.channel.send(Requests(new=[item for item, _ in batch]))
        except ValueError as exc:
            if len(batch) == 1 or "exceeds ring capacity" not in str(exc):
                raise
            mid = len(batch) // 2
            await self._send_staged(batch[:mid])
            await self._send_staged(batch[mid:])
            return
        for _, future in batch:
            if not future.done():
                future.set_result(sent)

    async def _send_new(self, new: NewRequest) -> int | None:
        if (self.entering <= 1 or len(new.prompt.data) >= 65536) and not self._staged_new:
            return await self.channel.send(Requests(new=[new]))
        fut: asyncio.Future[int | None] = asyncio.get_running_loop().create_future()
        self._staged_new.append((new, fut))
        if self._stage_flushing:
            if len(self._staged_new) >= self.entering:
                self._stage_ready.set()
            return await asyncio.shield(fut)
        self._stage_flushing = True
        try:
            while self._staged_new:
                deadline = time.monotonic() + 0.012
                while len(self._staged_new) < self.entering:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._stage_ready.clear()
                    if len(self._staged_new) >= self.entering:
                        break
                    with suppress(TimeoutError):
                        await asyncio.wait_for(self._stage_ready.wait(), timeout=rem)
                batch = self._staged_new[:]
                self._staged_new.clear()
                try:
                    await self._send_staged(batch)
                except BaseException as exc:
                    for _, f in batch:
                        if not f.done():
                            f.set_exception(exc)
                    if not self._staged_new:
                        raise
                    continue
            return await fut
        finally:
            self._stage_flushing = False

    async def _submit(self, request: OpenAICompletionRequest, *, chat: bool) -> int:
        if self.failure is not None:
            raise HTTPException(503, self.failure)
        if request.model != self.model:
            raise HTTPException(404, "unknown model")
        if request.n != 1:
            raise HTTPException(400, "this frontend supports n=1")
        if not (-2.0 <= request.presence_penalty <= 2.0 and -2.0 <= request.frequency_penalty <= 2.0):
            raise HTTPException(400, "presence_penalty and frequency_penalty must be between -2 and 2")
        if request.max_tokens > self.max_tokens or request.top_k < -1:
            raise HTTPException(400, "generation limit or top_k is out of range")
        stops = [request.stop] if isinstance(request.stop, str) else request.stop
        if any(not s for s in stops):
            raise HTTPException(400, "stop strings must not be empty")
        pd_req: PDRequest | None = None
        if request.pd_export is not None and request.pd_import is not None:
            raise HTTPException(400, "a request cannot specify both pd_export and pd_import")
        if request.pd_export is not None:
            try:
                pd_req = PDRequest(export=msgspec.convert(request.pd_export, PDExportMeta))
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(400, f"invalid pd_export: {exc}") from exc
        elif request.pd_import is not None:
            try:
                pd_req = PDRequest(imp=msgspec.convert(request.pd_import, PDImportMeta))
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(400, f"invalid pd_import: {exc}") from exc
        else:
            nested = request.disagg if isinstance(request.disagg, dict) else {}
            raw_room = request.bootstrap_room if request.bootstrap_room is not None else nested.get("bootstrap_room")
            if raw_room is not None and str(raw_room).strip():
                room = str(raw_room).strip()
                role = self.pd_role()
                raw_owner_addrs = nested.get("owner_addrs")
                owner_addrs = tuple(str(a).strip() for a in raw_owner_addrs) if isinstance(raw_owner_addrs, list) else ()
                if len(self.pd_status_endpoints()) > 1 and not owner_addrs:
                    raise HTTPException(
                        400,
                        "bootstrap_host/bootstrap_port single-endpoint mode requires a single-rank engine; "
                        "use pd_export/pd_import or provide disagg.owner_addrs",
                    )
                if role == "prefill":
                    pd_req = PDRequest(export=PDExportMeta(transfer_id=room))
                elif role == "decode":
                    raw_host = request.bootstrap_host if request.bootstrap_host is not None else nested.get("bootstrap_host")
                    raw_port = request.bootstrap_port if request.bootstrap_port is not None else nested.get("bootstrap_port")
                    owner_addr = str(nested.get("owner_addr") or "").strip()
                    if not owner_addr and raw_host:
                        host_s = str(raw_host).strip()
                        if "://" in host_s:
                            owner_addr = host_s
                        elif raw_port:
                            owner_addr = f"tcp://{host_s}:{int(raw_port)}"
                        else:
                            owner_addr = host_s
                    emit_first = bool(nested.get("emit_first_token", False))
                    pd_req = PDRequest(
                        imp=PDImportMeta(
                            transfer_id=room,
                            owner_addr=owner_addr or (owner_addrs[0] if owner_addrs else ""),
                            emit_first_token=emit_first,
                            owner_addrs=owner_addrs,
                        )
                    )
        stop_ids = sorted(set(request.stop_token_ids) |
                          (set() if request.ignore_eos else set(self.tokenizer.stop_token_ids)))
        prompt_col: Column | None = None
        prompt_len = 0
        vocab_size = getattr(self.tokenizer, "vocab_size", 0)
        if request.prompt_token_ids is not None:
            if chat or request.prompt is not None:
                raise HTTPException(400, "token input requires completions and no text prompt")
            prompt = request.prompt_token_ids
            if vocab_size and request.stop_token_ids and (
                min(request.stop_token_ids) < 0 or max(request.stop_token_ids) >= vocab_size
            ):
                raise HTTPException(400, "token ID is outside the vocabulary")
            prompt_len = len(prompt)
            if prompt_len >= 8192:
                try:
                    raw_prompt = await asyncio.to_thread(_pack_and_check_tokens, prompt, vocab_size)
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
                prompt_col = Column("i64", raw_prompt)
            elif prompt_len:
                if vocab_size and (min(prompt) < 0 or max(prompt) >= vocab_size):
                    raise HTTPException(400, "token ID is outside the vocabulary")
                prompt_col = Column.of("i64", prompt)
        elif (pd_req is not None and pd_req.imp is not None and pd_req.imp.expected_prompt_len > 0
              and request.prompt is None and not request.messages):
            prompt_len = int(pd_req.imp.expected_prompt_len)
            prompt_col = Column("i64", _ONE_I64 * prompt_len)
            pd_req = PDRequest(imp=msgspec.structs.replace(pd_req.imp, synthetic_prompt=True))
        elif chat:
            if not request.messages:
                raise HTTPException(400, "messages must not be empty")
            msgs = [Message(m.role, m.content) for m in request.messages]
            chat_fn = getattr(self.tokenizer, "chat_i64_bytes", None)
            if chat_fn is not None:
                raw_bytes, prompt_len = await asyncio.to_thread(chat_fn, msgs)
                if prompt_len:
                    prompt_col = Column("i64", raw_bytes)
            else:
                prompt = await asyncio.to_thread(self.tokenizer.chat, msgs)
                prompt_len = len(prompt)
                if prompt_len:
                    prompt_col = Column.of("i64", prompt)
        else:
            if request.prompt is None:
                raise HTTPException(400, "prompt is required")
            enc_fn = getattr(self.tokenizer, "encode_i64_bytes", None)
            if enc_fn is not None:
                raw_bytes, prompt_len = await asyncio.to_thread(enc_fn, request.prompt)
                if prompt_len:
                    prompt_col = Column("i64", raw_bytes)
            else:
                prompt = await asyncio.to_thread(self.tokenizer.encode, request.prompt)
                prompt_len = len(prompt)
                if prompt_len:
                    prompt_col = Column.of("i64", prompt)
        if prompt_col is None or prompt_len == 0:
            raise HTTPException(400, "tokenized prompt must not be empty")
        grammar = None
        token_only_pd_import = (
            not chat
            and request.prompt is None
            and not request.messages
            and pd_req is not None
            and pd_req.imp is not None
        )
        has_token_input = request.prompt_token_ids is not None or token_only_pd_import
        if request.structural_tag is not None:
            if self.compile_tag is None or not has_token_input or stops or not stop_ids:
                raise HTTPException(400, "structural tags require enabled token completions with token stops")
            if any(t < 0 or t >= vocab_size for t in stop_ids):
                raise HTTPException(400, "structural tag stop ID is outside the vocabulary")
            try:
                tag = request.structural_tag
                if isinstance(tag, str):
                    if len(tag.encode()) > MAX_STRUCTURAL_TAG_BYTES:
                        raise ValueError("structural tag exceeds the request limit")
                    tag = json.loads(tag)
                if not isinstance(tag, dict) or tag.get("type") != "structural_tag" or "format" not in tag:
                    raise ValueError("expected an XGrammar structural tag")
                grammar = json.dumps(tag, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                if len(grammar.encode()) > MAX_STRUCTURAL_TAG_BYTES:
                    raise ValueError("structural tag exceeds the request limit")
                await asyncio.to_thread(self.compile_tag, grammar)
            except Exception as exc:  # native compiler or invalid per-request grammar
                raise HTTPException(400, "invalid structural tag") from exc
        if len(self.states) >= self.max_requests:
            raise HTTPException(503, "frontend request capacity reached")
        uid = self.uid_counter
        self.uid_counter += 1
        self.ack_map[uid], self.event_map[uid] = [], asyncio.Event()
        identity = self.identity()
        skip_detok = request.skip_detokenize and request.stream and not stops
        decoder = None if skip_detok else self.detokenizer.open(stops)
        self.states[uid] = RequestState(decoder, prompt_len, identity, identities=[identity])
        sampling = SamplingParams(request.temperature, request.top_p, request.top_k, request.seed,
                                  grammar, tuple(stop_ids) if grammar is not None else (),
                                  presence_penalty=request.presence_penalty,
                                  frequency_penalty=request.frequency_penalty)
        new = NewRequest(uid, prompt_col, sampling, request.max_tokens, stop_ids,
                         pd=pd_req,
                         external_id=request.request_id or "")
        try:
            sent = await self._send_new(new)
        except asyncio.CancelledError:
            self.forget(uid)  # the client went away while it was being sent
            raise
        except Exception as exc:  # noqa: BLE001 - this request alone fails, and says why
            self.forget(uid)
            raise HTTPException(500, f"the request could not be sent: {type(exc).__name__}: {exc}") from exc
        if sent is None:
            self.forget(uid)
            raise HTTPException(503, "no scheduler is reachable right now")
        state = self.states[uid]
        state.incarnation = sent
        self._end_replaced()
        if sent < self.incarnation:  # it went to an instance already known replaced
            self._lost(uid, state)
        return uid

    async def wait_for_ack(self, uid: int) -> AsyncGenerator[UserReply]:
        event = self.event_map[uid]
        ack_list = self.ack_map[uid]
        while True:
            if not ack_list:
                await event.wait()
            event.clear()
            pending = ack_list[:]
            ack_list.clear()
            for ack in pending:
                yield ack
                if ack.finished:
                    return

    async def wait_for_ack_coalesced(self, uid: int, interval_s: float) -> AsyncGenerator[UserReply]:
        """Coalesce mid-stream token acks over ``interval_s`` while flushing the first and final frames immediately."""
        event = self.event_map[uid]
        ack_list = self.ack_map[uid]
        loop = asyncio.get_running_loop()
        first_emitted = False
        last_emit = 0.0
        buf_tokens: list[int] = []
        buf_text: list[str] = []
        buf_cached: int | None = None

        def _flush(
            *,
            finished: bool = False,
            reason: FinishReason | None = None,
            pd_handoff: PDHandoff | None = None,
        ) -> UserReply:
            nonlocal first_emitted, last_emit, buf_tokens, buf_text, buf_cached
            reply = UserReply(
                uid,
                "".join(buf_text) if buf_text else "",
                finished,
                reason,
                token_ids=buf_tokens,
                pd_handoff=pd_handoff,
                cached_tokens=buf_cached,
            )
            buf_tokens = []
            buf_text = []
            buf_cached = None
            first_emitted = True
            last_emit = loop.time()
            return reply

        while True:
            if not ack_list:
                if buf_tokens or buf_text or buf_cached is not None:
                    rem = (last_emit + interval_s) - loop.time()
                    if rem <= 0.0:
                        yield _flush()
                        continue
                    try:
                        await asyncio.wait_for(event.wait(), timeout=rem)
                    except TimeoutError:
                        if not ack_list:
                            yield _flush()
                            continue
                else:
                    await event.wait()
            event.clear()
            pending = ack_list[:]
            ack_list.clear()
            for ack in pending:
                if ack.error:
                    if buf_tokens or buf_text or buf_cached is not None:
                        yield _flush()
                    yield ack
                    return
                if ack.token_ids:
                    buf_tokens.extend(ack.token_ids)
                if ack.incremental_output:
                    buf_text.append(ack.incremental_output)
                if buf_cached is None and ack.cached_tokens is not None:
                    buf_cached = ack.cached_tokens
                if ack.finished:
                    yield _flush(finished=True, reason=ack.reason, pd_handoff=ack.pd_handoff)
                    return
                if ack.pd_handoff is not None:
                    yield _flush(pd_handoff=ack.pd_handoff)
                    continue
                if not first_emitted:
                    yield _flush()
                    continue
                if loop.time() - last_emit >= interval_s:
                    yield _flush()

    async def _send_abort(self, uid: int, state: RequestState, reason: str) -> None:
        """Best effort: a scheduler that cannot be reached holds nothing to abort for long, and a
        replaced one never had the request."""
        if not state.abort_sent:
            state.abort_sent = True
            await self.channel.send(Requests(abort=[AbortRequest(uid, reason)]))
            self._end_replaced()

    async def abort_user(self, uid: int, reason: str = "client disconnected") -> bool:
        state = self.states.get(uid)
        if state is None or state.finished:
            return False
        await self._send_abort(uid, state, reason)
        state.finished = True
        self._ack(UserReply(uid, "", True, "abort"))
        return True

    def forget(self, uid: int) -> None:
        self.states.pop(uid, None)
        self.ack_map.pop(uid, None)
        self.event_map.pop(uid, None)
        if not self.states:
            gc.collect(0)

    def usage(self, uid: int) -> dict[str, Any]:
        state = self.states[uid]
        return {
            "prompt_tokens": state.prompt_tokens,
            "completion_tokens": state.completion_tokens,
            "total_tokens": state.prompt_tokens + state.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": state.cached_tokens},
        }

    async def stream_completions(
        self,
        uid: int,
        chat: bool,
        token_output: bool = False,
        stream_interval_ms: float = 0.0,
    ) -> AsyncGenerator[bytes]:
        first_chunk = True
        cmpl_prefix = f'data: {{"id": "cmpl-{uid}", "object": "text_completion", "created": '
        chat_prefix = f'data: {{"id": "chatcmpl-{uid}", "object": "chat.completion.chunk", "created": '
        model_mid = f', "model": {self._model_json}, "choices": [{{"index": 0, "finish_reason": null, '
        cmpl_prefix_b = cmpl_prefix.encode()
        chat_prefix_b = chat_prefix.encode()
        model_mid_b = model_mid.encode()
        cached_sec = -1
        now_b = b""
        json_dumps_b = _orjson.dumps if _orjson is not None else _JSON_ENC.encode
        acks = (
            self.wait_for_ack_coalesced(uid, stream_interval_ms / 1000.0)
            if stream_interval_ms > 0.0
            else self.wait_for_ack(uid)
        )
        try:
            async for ack in acks:
                if ack.error:
                    kind = "invalid_request_error" if ack.error_status < 500 else "server_error"
                    yield self.sse({"error": {"message": ack.error, "type": kind, "code": ack.error_status}})
                    break
                cur_sec = self._now_sec
                if cur_sec != cached_sec:
                    cached_sec = cur_sec
                    now_b = str(cur_sec).encode()
                if (
                    token_output
                    and not chat
                    and not ack.finished
                    and ack.cached_tokens is None
                ):
                    first_chunk = False
                    txt_b = json_dumps_b(ack.incremental_output) if ack.incremental_output else b'""'
                    yield (
                        cmpl_prefix_b
                        + now_b
                        + model_mid_b
                        + b'"token_ids": '
                        + json_dumps_b(ack.token_ids)
                        + b', "text": '
                        + txt_b
                        + b"}]}\n\n"
                    )
                    continue
                if not token_output and not ack.finished and not (first_chunk and chat):
                    first_chunk = False
                    if not chat:
                        txt_b = json_dumps_b(ack.incremental_output) if ack.incremental_output else b'""'
                        yield cmpl_prefix_b + now_b + model_mid_b + b'"text": ' + txt_b + b"}]}\n\n"
                    else:
                        dlt_b = (b'{"content": ' + json_dumps_b(ack.incremental_output) + b"}"
                                 if ack.incremental_output else b"{}")
                        yield chat_prefix_b + now_b + model_mid_b + b'"delta": ' + dlt_b + b"}]}\n\n"
                    continue
                delta: dict[str, str] = {}
                if first_chunk and chat:
                    delta["role"] = "assistant"
                first_chunk = False
                if ack.incremental_output:
                    delta["content"] = ack.incremental_output
                reason = ack.reason if ack.reason in ("stop", "length") else ("stop" if ack.finished else None)
                choice: dict[str, Any] = {"index": 0, "finish_reason": reason}
                if token_output:
                    choice["token_ids"] = ack.token_ids
                choice.update({"delta": delta} if chat else {"text": ack.incremental_output})
                chunk: dict[str, Any] = {
                    "id": f"{'chatcmpl' if chat else 'cmpl'}-{uid}",
                    "object": "chat.completion.chunk" if chat else "text_completion",
                    "created": self._now_sec, "model": self.model, "choices": [choice],
                }
                if ack.cached_tokens is not None:
                    chunk["prompt_cached_tokens"] = ack.cached_tokens
                if ack.finished:
                    chunk.update(usage=self.usage(uid), engine_finish_reason=ack.reason,
                                 engine_identities=self.states[uid].identities)
                    if ack.pd_handoff is not None:
                        chunk["pd_handoff"] = msgspec.structs.asdict(ack.pd_handoff)
                yield self.sse(chunk)
            yield b"data: [DONE]\n\n"
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    await self.abort_user(uid)
            finally:
                self.forget(uid)

    @staticmethod
    def sse(value: dict[str, Any]) -> bytes:
        if _orjson is not None:
            return b"data: " + _orjson.dumps(value) + b"\n\n"
        return b"data: " + _JSON_ENC.encode(value) + b"\n\n"


def create_app(manager: FrontendManager) -> FastAPI:
    from .ipc import FrontendIpcServer

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        ipc_server: FrontendIpcServer | None = None
        try:
            await manager.start()
            if os.environ.get("RSINFER_FRONTEND_IPC", "1").lower() not in ("0", "false", "no"):
                ipc_server = FrontendIpcServer(manager)
                await ipc_server.start()
            yield
        finally:
            if ipc_server is not None:
                await ipc_server.close()
            await manager.shutdown()

    app = FastAPI(title="rsinfer", lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        kind = "invalid_request_error" if exc.status_code < 500 else "server_error"
        return JSONResponse({"error": {"message": str(exc.detail), "type": kind}},
                            status_code=exc.status_code, headers=exc.headers)

    @app.get("/health")
    async def health() -> dict[str, str]:
        if manager.failure:
            raise HTTPException(503, manager.failure)
        if manager.engine_fault and manager.identity() == manager.engine_fault_identity:
            raise HTTPException(503, manager.engine_fault)
        return {"status": "ok"}

    def _query_pd_workers() -> list[dict[str, Any]]:
        endpoints = manager.pd_status_endpoints()
        if not endpoints:
            return []
        ctx = zmq.Context.instance()
        out: list[dict[str, Any]] = []
        ident = manager.identity()
        for ep in endpoints:
            sock = ctx.socket(zmq.DEALER)
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.RCVTIMEO, 1000)
            sock.setsockopt(zmq.SNDTIMEO, 1000)
            try:
                sock.connect(ep)
                cmd = PDCommand(identity=ident, operation="status")
                sock.send_multipart([b"", msgspec.msgpack.encode(cmd)])
                frames = sock.recv_multipart()
                rep = msgspec.msgpack.decode(frames[-1], type=PDReply)
                out.append(rep.stats if rep.ok else {"ok": False, "error": rep.error})
            except Exception as exc:  # noqa: BLE001
                out.append({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            finally:
                sock.close(0)
        return out

    @app.get("/pd/info")
    async def pd_info() -> dict[str, Any]:
        workers = await asyncio.to_thread(_query_pd_workers)
        return {
            "model": manager.model,
            "identity": manager.identity(),
            "pd_role": manager.pd_role(),
            "open_requests": manager.open_requests(),
            "closed": manager.closed(),
            "workers": workers,
        }

    @app.post("/tokenize")
    async def tokenize(req: TokenizeRequest) -> dict[str, Any]:
        if req.messages:
            msgs = [Message(m.role, m.content) for m in req.messages]
            ids = await asyncio.to_thread(manager.tokenizer.chat, msgs)
        elif req.prompt is not None:
            ids = await asyncio.to_thread(manager.tokenizer.encode, req.prompt)
        else:
            raise HTTPException(400, "prompt or messages is required")
        return {"token_ids": [int(t) for t in ids], "count": len(ids)}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        model: dict[str, Any] = {
            "id": manager.model, "object": "model", "created": int(time.time()), "owned_by": "rsinfer",
        }
        if manager.compile_tag is not None:
            model["capabilities"] = ["structural_tag"]
        if manager.ipc_path:
            model["ipc_path"] = manager.ipc_path
        return {"object": "list", "data": [model]}

    @app.delete("/v1/requests/{uid}")
    async def cancel(uid: int) -> dict[str, Any]:
        return {"id": uid, "cancelled": await manager.abort_user(uid, "explicit cancellation")}

    async def completion(req: OpenAICompletionRequest, request: Request, chat: bool) -> Any:
        uid = await manager.submit(req, chat=chat)
        headers = {"x-engine-identity": manager.states[uid].identity, "x-request-id": str(uid)}
        if req.stream:
            token_output = req.prompt_token_ids is not None or req.skip_detokenize
            return StreamingResponse(
                manager.stream_completions(
                    uid, chat, token_output,
                    stream_interval_ms=max(req.stream_interval_ms, manager.min_stream_interval_ms()),
                ),
                media_type="text/event-stream",
                headers=headers,
            )

        async def collect() -> tuple[str, UserReply]:
            chunks: list[str] = []
            async for ack in manager.wait_for_ack(uid):
                if ack.error:
                    raise HTTPException(ack.error_status, ack.error, headers={"Retry-After": str(RETRY_AFTER_S)}
                                        if ack.error_status == 503 else None)
                chunks.append(ack.incremental_output)
                if ack.finished:
                    return "".join(chunks), ack
            raise HTTPException(503, "scheduler ended without a final result")

        task = asyncio.create_task(collect())
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=0.05)
                if await request.is_disconnected():
                    await manager.abort_user(uid)
                    raise HTTPException(499, "client disconnected")
            content, last = task.result()
            reason = last.reason if last.reason in ("stop", "length") else "stop"
            choice: dict[str, Any] = {"index": 0, "finish_reason": reason}
            choice.update({"message": {"role": "assistant", "content": content}} if chat else {"text": content})
            body: dict[str, Any] = {
                "id": f"{'chatcmpl' if chat else 'cmpl'}-{uid}",
                "object": "chat.completion" if chat else "text_completion",
                "created": int(time.time()), "model": manager.model, "choices": [choice],
                "usage": manager.usage(uid), "engine_finish_reason": last.reason,
                "engine_identities": manager.states[uid].identities,
            }
            if last.pd_handoff is not None:
                body["pd_handoff"] = msgspec.structs.asdict(last.pd_handoff)
            return JSONResponse(body, headers=headers)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError, HTTPException):
                await task
            try:
                with anyio.CancelScope(shield=True):
                    await manager.abort_user(uid)
            finally:
                manager.forget(uid)

    def _decode_fast_or_pydantic(raw: bytes) -> OpenAICompletionRequest:
        req: OpenAICompletionRequest | None = None
        try:
            req = _fast_body_to_request(_FAST_COMPLETION_DEC.decode(raw))
        except Exception:  # noqa: BLE001 - fall back to Pydantic for exact 422 errors
            req = None
        if req is None:
            try:
                req = OpenAICompletionRequest.model_validate_json(raw)
            except ValidationError as exc:
                raise HTTPException(422, exc.errors()) from exc
        return req

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Any:
        req = _decode_fast_or_pydantic(await request.body())
        return await completion(req, request, True)

    @app.post("/v1/completions")
    async def text(request: Request) -> Any:
        req = _decode_fast_or_pydantic(await request.body())
        return await completion(req, request, False)

    return app


class Gate:
    """``frontend.http``'s ``drain`` action (doc/specs/empty-apply.md). Called by the process host
    at its safe points, while the requests run on the server's thread: it only sets and reads
    plain attributes. In every mode the gate closes until the change committed or was undone;
    ``refuse`` fails the change if a request is open. With ``force`` the scheduler ends them,
    and their responses close here."""

    def __init__(self, manager: FrontendManager) -> None:
        self.manager = manager

    def start_drain(self, args: dict[str, Any]) -> None:
        mode = str(args.get("mode", "refuse"))
        # Closed first, counted after: ``submit`` counts itself before it looks at the gate, so a
        # request either is counted here or finds the gate closed. ``abort()`` opens it again.
        self.manager.gate = mode
        if mode == "refuse" and (n := self.manager.open_requests()):
            raise RuntimeError(f"the frontend has {n} open request(s). {HINT}")

    def drained(self) -> bool:
        return self.manager.gate is None or self.manager.open_requests() == 0

    def drain_deadline(self) -> dict[str, int]:
        raise TimeoutError(f"the frontend still has {self.manager.open_requests()} open request(s); nothing was "
                           "ended for this change, and requests come in again. Retry with a longer --wait-empty, "
                           "or with --force.")

    def commit(self) -> None:
        self.manager.gate = None

    def abort(self) -> None:
        self.manager.gate = None
