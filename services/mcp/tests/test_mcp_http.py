# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The HTTP transport keeps DNS rebinding protection and checks the bearer token."""

from typing import Any

import anyio
import pytest
from starlette.types import Receive, Scope, Send

from selene_mcp.http_app import BearerToken, transport_security
from selene_mcp.settings import ServerConfig

TOKEN = "a-long-enough-test-token"


async def _ok(scope: Scope, receive: Receive, send: Send) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def _status(path: str, authorization: str | None) -> int:
    headers = [] if authorization is None else [(b"authorization", authorization.encode())]
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b""}

    async def send(message: Any) -> None:
        sent.append(message)

    scope = {"type": "http", "path": path, "headers": headers, "method": "POST"}
    anyio.run(BearerToken(_ok, TOKEN), scope, receive, send)
    return int(sent[0]["status"])


def test_the_token_is_required_on_mcp() -> None:
    assert _status("/mcp", None) == 401
    assert _status("/mcp", "Bearer wrong-token-of-some-length") == 401
    assert _status("/mcp", f"Bearer {TOKEN}") == 200


def test_the_health_check_stays_open() -> None:
    assert _status("/healthz", None) == 200


def test_a_short_token_is_refused() -> None:
    with pytest.raises(ValueError, match="16 characters"):
        BearerToken(_ok, "short")


def test_public_hosts_are_added_to_loopback() -> None:
    settings = transport_security(["vps-1234.vps.ovh.net", " "])
    assert settings.enable_dns_rebinding_protection
    assert "127.0.0.1:*" in settings.allowed_hosts
    assert "vps-1234.vps.ovh.net" in settings.allowed_hosts
    assert "https://vps-1234.vps.ovh.net" in settings.allowed_origins


def test_the_configuration_reads_hosts_and_token() -> None:
    config = ServerConfig.from_env(
        {"SELENE_MCP_ALLOWED_HOSTS": "a.example, b.example", "SELENE_MCP_TOKEN": TOKEN}
    )
    assert config.allowed_hosts == ("a.example", "b.example")
    assert config.token == TOKEN
    assert TOKEN not in repr(config)
