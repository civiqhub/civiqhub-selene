# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The page docs/mcp.md documents every tool, setting and variable of the server.

The documentation of the server is versioned with it: a change that adds a tool, a setting
or a ``SELENE_MCP_*`` variable without documenting it fails here.
"""

import re
from pathlib import Path

import anyio
from mcp import Client

from selene_mcp import datasets, settings, tools
from selene_mcp.datasets import load_datasets
from selene_mcp.server import build_server

ROOT = Path(__file__).resolve().parents[3]
PAGE = ROOT / "docs" / "mcp.md"
SOURCES = ROOT / "services" / "mcp" / "src" / "selene_mcp"


def _page() -> str:
    return PAGE.read_text(encoding="utf-8")


def _listed() -> tuple[set[str], set[str], set[str]]:
    async def run() -> tuple[set[str], set[str], set[str]]:
        async with Client(build_server(load_datasets(None))) as client:
            listed_tools = {tool.name for tool in (await client.list_tools()).tools}
            resources = {str(r.uri) for r in (await client.list_resources()).resources}
            prompts = {prompt.name for prompt in (await client.list_prompts()).prompts}
            return listed_tools, resources, prompts

    return anyio.run(run)


def test_every_tool_resource_and_prompt_is_documented() -> None:
    page = _page()
    listed_tools, resources, prompts = _listed()
    missing = sorted(name for name in listed_tools | resources | prompts if f"`{name}`" not in page)
    assert not missing, f"docs/mcp.md does not document {missing}"


def test_every_setting_is_documented_with_its_default() -> None:
    page = _page()
    defaults = tools.describe_pipeline()["settings"]
    for name in settings.SETTING_DOCS:
        row = next((line for line in page.splitlines() if line.startswith(f"| `{name}` |")), "")
        assert row, f"docs/mcp.md has no row for the setting {name}"
        default = defaults[name]["default"]
        assert f"| {default:.2f} |" in row or f"| {default} |" in row, (name, default, row)
    assert str(settings.MAX_DRAWS) in page


def test_every_environment_variable_is_documented() -> None:
    page = _page()
    code = "\n".join(path.read_text(encoding="utf-8") for path in SOURCES.glob("*.py"))
    variables = set(re.findall(r"SELENE_MCP_[A-Z_]+", code))
    assert variables, "no SELENE_MCP_* variable found in the code"
    missing = sorted(name for name in variables if f"| `{name}` |" not in page)
    assert not missing, f"docs/mcp.md has no row for {missing}"


def test_the_limits_of_the_data_are_the_code_limits() -> None:
    page = _page()
    assert f"2 to {datasets.MAX_LEVELS} levels" in page
    assert f"{datasets.MAX_ITEMS} items" in page
    assert f"{datasets.MAX_FILE_BYTES // (1024 * 1024)} MB" in page
    assert f"at most {tools.MAX_INLINE_ITEMS} items" in page
    assert datasets.DATASET_SCHEMA in page


def test_the_page_is_in_the_table_of_contents() -> None:
    """The page hangs under the page of the computation service, in the Guides section."""
    service = (ROOT / "docs" / "service.md").read_text(encoding="utf-8")
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    assert "<mcp>" in service
    assert "<service>" in index
