#!/usr/bin/env python3
"""The router in front of a prefill engine and a decode engine (doc/specs/2026-11-27-pd-disaggregation.md),
as SGLang's mini load balancer: each completion or chat request gets a random ``bootstrap_room`` and
goes to both engines at once, to the prefill engine for one token (not streamed) and to the decode
engine as the client asked. The client gets the decode engine's answer; the prefill engine's is read
and dropped. If the prefill engine fails, the decode engine hears of it over the bootstrap sockets (or
waits ``--disaggregation-timeout``) and computes the prompt itself.

    uv run python deploy/rsinfer.py serve ... --run run/prefill --port 8001 --disaggregation-mode prefill \\
        --disaggregation-bootstrap-port 8998 --disaggregation-transfer-port 9100
    uv run python deploy/rsinfer.py serve ... --run run/decode --port 8002 --disaggregation-mode decode \\
        --disaggregation-bootstrap-port 8999 --disaggregation-transfer-port 9200
    uv run python deploy/pd_router.py --prefill http://HOST:8001 --decode http://HOST:8002 --bootstrap HOST:8998 --port 8000

Two engines on one host need ports of their own (each worker takes the transfer port plus its rank);
On CUDA the decode engine reads the prefill engine's GPU memory with Mooncake's Transfer Engine (TCP, or RDMA
with ``--disaggregation-ib-device``); ``--disaggregation-transfer-backend stream`` goes through host memory.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


def _note(text: str) -> None:
    print(f"pd_router: {text}", file=sys.stderr, flush=True)


def build(prefill: str, decode: str, bootstrap: str) -> FastAPI:
    """``bootstrap``: ``host:port`` of the prefill engine's ``--disaggregation-bootstrap-port``, as the
    decode engine reaches it."""
    host, _, port = bootstrap.rpartition(":")
    if not host or not port.isdigit():
        raise ValueError(f"--bootstrap {bootstrap!r}: host:port")
    client = httpx.AsyncClient(timeout=None)
    prefilling: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        yield
        for task in prefilling:
            task.cancel()
        await client.aclose()

    app = FastAPI(lifespan=lifespan)

    async def to_prefill(path: str, body: dict[str, Any]) -> None:
        try:
            r = await client.post(f"{prefill}{path}", json=body)
            if r.status_code >= 400:
                _note(f"room {body['bootstrap_room']}: the prefill engine answered {r.status_code}: {r.text[:300]}")
        except httpx.HTTPError as e:
            _note(f"room {body['bootstrap_room']}: the prefill engine: {type(e).__name__}: {e}")

    async def forward(path: str, request: Request) -> Response:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(400, "the request body must be a JSON object")
        paired: dict[str, Any] = {**body, "bootstrap_host": host, "bootstrap_port": int(port),
                                  "bootstrap_room": random.getrandbits(63)}
        task = asyncio.create_task(to_prefill(path, {**paired, "max_tokens": 1, "stream": False}))
        prefilling.add(task)
        task.add_done_callback(prefilling.discard)
        try:
            answer = await client.send(client.build_request("POST", f"{decode}{path}", json=paired), stream=True)
        except httpx.HTTPError as e:
            raise HTTPException(502, f"the decode engine: {type(e).__name__}: {e}") from e
        kind = answer.headers.get("content-type", "application/json")
        if not paired.get("stream") or answer.status_code >= 400:
            try:
                content = await answer.aread()
            finally:
                await answer.aclose()
            return Response(content, answer.status_code, media_type=kind)

        async def relay() -> AsyncIterator[bytes]:
            try:
                async for chunk in answer.aiter_raw():
                    yield chunk
            finally:
                await answer.aclose()  # also when the client goes: the decode engine ends the request

        return StreamingResponse(relay(), answer.status_code, media_type=kind)

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await forward("/v1/completions", request)

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        return await forward("/v1/chat/completions", request)

    @app.get("/v1/models")
    async def models() -> Response:
        r = await client.get(f"{decode}/v1/models")
        return Response(r.content, r.status_code, media_type=r.headers.get("content-type"))

    @app.get("/health")
    async def health() -> Response:
        status: dict[str, int | str] = {}
        for name, url in (("prefill", prefill), ("decode", decode)):
            try:
                status[name] = (await client.get(f"{url}/health", timeout=5)).status_code
            except httpx.HTTPError as e:
                status[name] = f"{type(e).__name__}"
        ok = all(v == 200 for v in status.values())
        return JSONResponse(status, 200 if ok else 503)

    return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefill", required=True, help="the prefill engine's URL")
    p.add_argument("--decode", required=True, help="the decode engine's URL")
    p.add_argument("--bootstrap", required=True,
                   help="host:port of the prefill engine's --disaggregation-bootstrap-port, as the decode engine reaches it")
    p.add_argument("--host", "--bind", dest="host", default="127.0.0.1", help="the interface to listen on")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    uvicorn.run(build(args.prefill.rstrip("/"), args.decode.rstrip("/"), args.bootstrap), host=args.host,
                port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
