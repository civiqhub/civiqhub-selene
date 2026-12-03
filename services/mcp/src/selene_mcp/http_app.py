# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The streamable HTTP application: DNS rebinding protection and an optional bearer token.

On loopback, the SDK protects the server against DNS rebinding by itself. Anywhere else
(``0.0.0.0`` in a container behind a reverse proxy), this module keeps the protection on:
loopback plus the public host names of ``SELENE_MCP_ALLOWED_HOSTS``. When
``SELENE_MCP_TOKEN`` is set, every request except ``GET /healthz`` must carry
``Authorization: Bearer <token>``; the token is compared in constant time and never logged.
"""

import hmac
from collections.abc import Sequence

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.types import ASGIApp, Receive, Scope, Send

__all__ = ["BearerToken", "build_app", "transport_security"]

_LOOPBACK_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
_LOOPBACK_ORIGINS = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]
_OPEN_PATHS = frozenset({"/healthz"})


def transport_security(allowed_hosts: Sequence[str]) -> TransportSecuritySettings:
    """DNS rebinding protection for loopback and the given public host names."""
    hosts = [host.strip() for host in allowed_hosts if host.strip()]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[*_LOOPBACK_HOSTS, *hosts],
        allowed_origins=[*_LOOPBACK_ORIGINS, *(f"https://{host}" for host in hosts)],
    )


class BearerToken:
    """ASGI middleware: refuse with 401 any HTTP request without the expected bearer token."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        if len(token) < 16:
            raise ValueError("SELENE_MCP_TOKEN has at least 16 characters")
        self.app = app
        self._expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in _OPEN_PATHS:
            await self.app(scope, receive, send)
            return
        given = dict(scope["headers"]).get(b"authorization", b"")
        if hmac.compare_digest(given, self._expected):
            await self.app(scope, receive, send)
            return
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"www-authenticate", b'Bearer realm="selene-mcp"'),
                ],
            }
        )
        await send({"type": "http.response.body", "body": b'{"error":"unauthorized"}'})


def build_app(
    server: MCPServer, host: str, allowed_hosts: Sequence[str], token: str | None
) -> ASGIApp:
    """The ASGI application of the streamable HTTP transport, at ``/mcp``."""
    loopback = host in ("127.0.0.1", "localhost", "::1")
    security = None if loopback and not allowed_hosts else transport_security(allowed_hosts)
    app: ASGIApp = server.streamable_http_app(
        streamable_http_path="/mcp", transport_security=security, host=host
    )
    return BearerToken(app, token) if token else app
