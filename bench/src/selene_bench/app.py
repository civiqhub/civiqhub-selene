# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The web application: one shared poller, a JSON snapshot, a server-sent event stream, the UI.

Prometheus is read by one background task, every ``refresh_seconds``, whatever the number of
viewers: a viewer never triggers a query. Each new snapshot is pushed to every open stream.
The bench sits behind Pomerium, which authenticates the viewer and checks the group
``selene-bench-access``; the application itself holds no session and shows no identity.
"""

import json
import logging
import pathlib
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import anyio
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .snapshot import Auditor

__all__ = ["Hub", "create_app"]

log = logging.getLogger("selene_bench")

STATIC = pathlib.Path(__file__).parent / "static"

SECURITY_HEADERS = {
    "content-security-policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "same-origin",
    "permissions-policy": "camera=(), microphone=(), geolocation=()",
}

MAX_STREAMS = 64
"""Open event streams at most; more are refused with 503 rather than holding memory."""

KEEPALIVE_SECONDS = 15.0


class Hub:
    """The last snapshot, and a way to wait for the next one."""

    def __init__(self) -> None:
        self.snapshot: dict[str, Any] | None = None
        self.version = 0
        self.streams = 0
        self._changed = anyio.Event()

    def publish(self, snapshot: dict[str, Any]) -> None:
        self.snapshot = snapshot
        self.version += 1
        changed, self._changed = self._changed, anyio.Event()
        changed.set()

    async def next(self, version: int, timeout: float) -> int:
        """Wait until a snapshot newer than ``version`` exists, or ``timeout`` passes."""
        if self.version > version:
            return self.version
        with anyio.move_on_after(timeout):
            await self._changed.wait()
        return self.version


class SecurityHeaders:
    """Adds the security headers to every answer, the stream included."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _ in headers}
                for name, value in SECURITY_HEADERS.items():
                    if name.encode() not in present:
                        headers.append((name.encode(), value.encode()))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, with_headers)


def _event(snapshot: dict[str, Any]) -> bytes:
    data = json.dumps(snapshot, separators=(",", ":")).encode()
    return b"event: snapshot\ndata: " + data + b"\n\n"


def create_app(
    auditor: Auditor,
    *,
    refresh_seconds: float,
    sleep: Callable[[float], Any] = anyio.sleep,
) -> Starlette:
    """The application; the lifespan runs the poller."""
    hub = Hub()

    async def poll() -> None:
        while True:
            try:
                snapshot = await anyio.to_thread.run_sync(auditor.run)
            except Exception:  # the poller must outlive any bug of one refresh
                log.exception(json.dumps({"event": "refresh_failed"}))
            else:
                hub.publish(snapshot)
            await sleep(refresh_seconds)

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        async with anyio.create_task_group() as group:
            group.start_soon(poll)
            log.info(json.dumps({"event": "bench_started", "refresh_seconds": refresh_seconds}))
            yield
            group.cancel_scope.cancel()

    async def index(_request: Request) -> Response:
        return FileResponse(STATIC / "index.html", headers={"cache-control": "no-store"})

    async def snapshot(_request: Request) -> Response:
        if hub.snapshot is None:
            return JSONResponse({"status": "starting"}, status_code=503)
        return JSONResponse(hub.snapshot, headers={"cache-control": "no-store"})

    async def stream(request: Request) -> Response:
        if hub.streams >= MAX_STREAMS:
            return JSONResponse({"error": "too many open streams"}, status_code=503)

        async def events() -> AsyncIterator[bytes]:
            hub.streams += 1
            try:
                version = 0
                yield b"retry: 5000\n\n"
                while not await request.is_disconnected():
                    newer = await hub.next(version, KEEPALIVE_SECONDS)
                    if newer > version and hub.snapshot is not None:
                        version = newer
                        yield _event(hub.snapshot)
                    else:
                        yield b": keepalive\n\n"
            finally:
                hub.streams -= 1

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"cache-control": "no-store", "x-accel-buffering": "no"},
        )

    async def healthz(_request: Request) -> Response:
        return JSONResponse({"status": "ok"})

    async def readyz(_request: Request) -> Response:
        ready = hub.snapshot is not None
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    app = Starlette(
        routes=[
            Route("/", index),
            Route("/api/snapshot", snapshot),
            Route("/api/stream", stream),
            Route("/healthz", healthz),
            Route("/readyz", readyz),
            Mount("/static", StaticFiles(directory=STATIC), name="static"),
        ],
        lifespan=lifespan,
    )
    app.add_middleware(SecurityHeaders)
    app.state.hub = hub
    return app
