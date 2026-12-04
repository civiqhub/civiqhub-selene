# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The tools through the MCP protocol, with the official client, in process."""

from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import anyio
from mcp import Client

from selene_mcp.datasets import load_datasets
from selene_mcp.server import build_server
from selene_mcp.settings import ServerConfig

T = TypeVar("T")

TOOLS = {
    "describe_pipeline",
    "list_datasets",
    "get_verdicts",
    "get_item",
    "place_histograms",
    "sweep_setting",
    "compare_settings",
}


def _with_client(body: Callable[[Client], Awaitable[T]]) -> T:
    async def run() -> T:
        async with Client(build_server(load_datasets(None))) as client:
            return await body(client)

    return anyio.run(run)


def test_the_server_lists_read_only_tools() -> None:
    async def body(client: Client) -> Any:
        return (await client.list_tools()).tools

    listed = _with_client(body)
    assert {tool.name for tool in listed} == TOOLS
    assert all(tool.annotations.read_only_hint for tool in listed)


def test_a_call_returns_the_structured_answer() -> None:
    async def body(client: Client) -> Any:
        return await client.call_tool(
            "get_verdicts",
            {"dataset": "synthetic-city-budget", "calls": ["debate"], "debate_threshold": 0.5},
        )

    result = _with_client(body)
    assert not result.is_error
    answer = result.structured_content
    assert answer["settings"]["debate_threshold"] == 0.5
    assert {item["call"] for item in answer["items"]} == {"debate"}


def test_every_setting_a_model_sees_has_an_explicit_name_and_description() -> None:
    async def body(client: Client) -> Any:
        return (await client.list_tools()).tools

    for tool in _with_client(body):
        properties = tool.input_schema.get("properties", {})
        for short in ("tau", "delta", "certainty", "draws", "seed"):
            assert short not in properties, (tool.name, short)
        for name, schema in properties.items():
            assert schema.get("description"), (tool.name, name)


def test_a_comparison_through_the_protocol() -> None:
    async def body(client: Client) -> Any:
        return await client.call_tool(
            "compare_settings",
            {
                "dataset": "synthetic-city-budget",
                "configurations": [{}, {"label": "cautious", "certainty_threshold": 0.95}],
            },
        )

    result = _with_client(body)
    assert not result.is_error, result.content
    labels = [c["label"] for c in result.structured_content["configurations"]]
    assert labels == ["engine defaults", "cautious"]


def test_an_unknown_field_of_a_configuration_is_refused() -> None:
    async def body(client: Client) -> Any:
        return await client.call_tool(
            "compare_settings",
            {"dataset": "synthetic-city-budget", "configurations": [{"tau": 0.3}]},
        )

    assert _with_client(body).is_error


def test_a_refused_call_reaches_the_agent_with_its_reason() -> None:
    async def body(client: Client) -> Any:
        return await client.call_tool("get_verdicts", {"dataset": "nope"})

    result = _with_client(body)
    assert result.is_error
    assert "unknown dataset" in result.content[0].text


def test_the_configuration_listens_on_loopback_by_default() -> None:
    config = ServerConfig.from_env({})
    assert (config.transport, config.host, config.port, config.data_dir) == (
        "stdio",
        "127.0.0.1",
        8765,
        None,
    )
