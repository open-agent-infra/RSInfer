"""Multiplexed binary Unix-domain IPC server for local FrontendManager streaming.

Bypasses per-request loopback TCP/HTTP/SSE/JSON overhead when a single-process
Python host (such as DashServing's worker-0) drives 500+ concurrent streams.
The standard FastAPI/uvicorn HTTP endpoints remain unchanged alongside this socket.

Wire framing: ``!I`` big-endian uint32 byte length followed by a MessagePack payload.

Client -> Server messages:
  [1, cid, body_dict]   submit a streaming completion request
  [2, cid]              cancel an in-flight request

Server -> Client messages (each frame is a batch list of events):
  [1, cid, uid]                                               accepted
  [2, cid, token_ids, finish_reason, cached, comp_toks, handoff]  chunk
  [3, cid, status_code, message]                              stream error
  [4, cid, status_code, message]                              submit rejected
"""

from __future__ import annotations

import asyncio
import os
import secrets
import struct
import tempfile
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import anyio
import msgspec
from fastapi import HTTPException
from pydantic import ValidationError

if TYPE_CHECKING:
    from .api import FrontendManager

_LEN_STRUCT = struct.Struct("!I")
_MAX_FRAME_BYTES = 64 << 20  # 64 MiB (accommodates 1M+ token prompts)

OP_SUBMIT = 1
OP_CANCEL = 2

EV_ACCEPTED = 1
EV_CHUNK = 2
EV_ERROR = 3
EV_REJECTED = 4


class FrontendIpcServer:
    """Asyncio Unix-domain socket server multiplexing FrontendManager streams."""

    def __init__(self, manager: FrontendManager, path: str | None = None) -> None:
        self.manager = manager
        self.path = path or os.path.join(tempfile.gettempdir(), f"rsi-{secrets.token_hex(8)}.sock")
        self._server: asyncio.AbstractServer | None = None
        self._clients: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        with suppress(FileNotFoundError):
            os.unlink(self.path)
        self._server = await asyncio.start_unix_server(self._on_connect, path=self.path, limit=_MAX_FRAME_BYTES)
        with suppress(OSError):
            os.chmod(self.path, 0o600)
        self.manager.ipc_path = self.path

    async def close(self) -> None:
        self.manager.ipc_path = None
        server = self._server
        self._server = None
        if server is not None:
            server.close()
        for task in list(self._clients):
            task.cancel()
        if self._clients:
            await asyncio.gather(*list(self._clients), return_exceptions=True)
            self._clients.clear()
        if server is not None:
            with suppress(Exception):
                await server.wait_closed()
        with suppress(FileNotFoundError, OSError):
            os.unlink(self.path)

    def _on_connect(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._handle_client(reader, writer))
        self._clients.add(task)
        task.add_done_callback(self._clients.discard)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        from .api import validate_dict_fast_or_pydantic

        pending_out: list[list[Any]] = []
        out_ready = asyncio.Event()
        tasks: dict[int, asyncio.Task[None]] = {}
        abort_tasks: set[asyncio.Task[Any]] = set()
        cid_to_uid: dict[int, int] = {}
        cancelled_cids: set[int] = set()
        writer_failed = False

        def enqueue(event: list[Any]) -> None:
            if not writer_failed:
                pending_out.append(event)
                out_ready.set()

        async def _writer_loop() -> None:
            nonlocal writer_failed
            try:
                while True:
                    await out_ready.wait()
                    out_ready.clear()
                    if not pending_out:
                        continue
                    batch = pending_out[:]
                    pending_out.clear()
                    payload = msgspec.msgpack.encode(batch)
                    writer.write(_LEN_STRUCT.pack(len(payload)) + payload)
                    await writer.drain()
            except asyncio.CancelledError:
                raise
            except (ConnectionError, OSError):
                writer_failed = True
                pending_out.clear()

        async def _run_request(cid: int, body: dict[str, Any]) -> None:
            uid: int | None = None
            try:
                try:
                    req = validate_dict_fast_or_pydantic(body)
                except ValidationError as exc:
                    enqueue([EV_REJECTED, cid, 422, str(exc)])
                    return
                if cid in cancelled_cids:
                    return
                try:
                    uid = await self.manager.submit(req, chat=False)
                except HTTPException as exc:
                    enqueue([EV_REJECTED, cid, int(exc.status_code), str(exc.detail)])
                    return
                cid_to_uid[cid] = uid
                enqueue([EV_ACCEPTED, cid, uid])
                if cid in cancelled_cids:
                    await self.manager.abort_user(uid, "explicit cancellation")
                    return
                interval_ms = max(req.stream_interval_ms, self.manager.min_stream_interval_ms())
                acks = (
                    self.manager.wait_for_ack_coalesced(uid, interval_ms / 1000.0)
                    if interval_ms > 0.0
                    else self.manager.wait_for_ack(uid)
                )
                async for ack in acks:
                    if writer_failed:
                        break
                    if ack.error:
                        enqueue([EV_ERROR, cid, ack.error_status, ack.error])
                        break
                    reason = ack.reason if ack.reason in ("stop", "length") else ("stop" if ack.finished else None)
                    comp_tokens: int | None = None
                    cached_tokens = ack.cached_tokens
                    handoff: dict[str, Any] | None = None
                    if ack.finished:
                        state = self.manager.states.get(uid)
                        if state is not None:
                            comp_tokens = state.completion_tokens
                            if cached_tokens is None:
                                cached_tokens = state.cached_tokens
                    if ack.pd_handoff is not None:
                        handoff = msgspec.structs.asdict(ack.pd_handoff)
                    enqueue([EV_CHUNK, cid, ack.token_ids, reason, cached_tokens, comp_tokens, handoff])
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                enqueue([EV_ERROR, cid, 500, f"{type(exc).__name__}: {exc}"])
            finally:
                cid_to_uid.pop(cid, None)
                cancelled_cids.discard(cid)
                tasks.pop(cid, None)
                if uid is not None:
                    try:
                        with anyio.CancelScope(shield=True):
                            await self.manager.abort_user(uid)
                    finally:
                        self.manager.forget(uid)

        writer_task = asyncio.create_task(_writer_loop())
        try:
            while not writer_failed:
                try:
                    hdr = await reader.readexactly(4)
                except (asyncio.IncompleteReadError, ConnectionError, OSError):
                    break
                (size,) = _LEN_STRUCT.unpack(hdr)
                if size == 0 or size > _MAX_FRAME_BYTES:
                    break
                try:
                    raw = await reader.readexactly(size)
                except (asyncio.IncompleteReadError, ConnectionError, OSError):
                    break
                try:
                    msg = msgspec.msgpack.decode(raw)
                except Exception:  # noqa: BLE001
                    break
                if not isinstance(msg, list) or len(msg) < 2:
                    continue
                op = msg[0]
                cid = int(msg[1])
                if op == OP_SUBMIT and len(msg) >= 3 and isinstance(msg[2], dict):
                    if cid in tasks:
                        enqueue([EV_REJECTED, cid, 400, "duplicate IPC request id"])
                        continue
                    cancelled_cids.discard(cid)
                    tasks[cid] = asyncio.create_task(_run_request(cid, msg[2]))
                elif op == OP_CANCEL:
                    uid = cid_to_uid.get(cid)
                    req_task = tasks.get(cid)
                    if uid is not None or req_task is not None:
                        cancelled_cids.add(cid)
                    if uid is not None:
                        atask = asyncio.create_task(self.manager.abort_user(uid, "explicit cancellation"))
                        abort_tasks.add(atask)
                        atask.add_done_callback(abort_tasks.discard)
                    elif req_task is not None:
                        req_task.cancel()
        except asyncio.CancelledError:
            raise
        finally:
            writer_failed = True
            for req_task in list(tasks.values()):
                req_task.cancel()
            if tasks or abort_tasks:
                with anyio.CancelScope(shield=True):
                    await asyncio.gather(*list(tasks.values()), *list(abort_tasks), return_exceptions=True)
            tasks.clear()
            abort_tasks.clear()
            cid_to_uid.clear()
            cancelled_cids.clear()
            writer_task.cancel()
            with suppress(asyncio.CancelledError):
                await writer_task
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
