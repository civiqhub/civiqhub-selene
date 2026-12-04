# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Command line: ``selene-mcp [--transport stdio|http] [--host H] [--port P] [--data-dir D]``.

Options override the ``SELENE_MCP_*`` environment variables. ``SELENE_MCP_ALLOWED_HOSTS``
and ``SELENE_MCP_TOKEN`` apply to the HTTP transport only (see :mod:`selene_mcp.http_app`).
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from selene_mcp.datasets import DatasetError, load_datasets
from selene_mcp.http_app import build_app
from selene_mcp.server import build_server
from selene_mcp.settings import ServerConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="selene-mcp", description=__doc__)
    parser.add_argument("--transport", choices=("stdio", "http"))
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--data-dir", type=Path)
    arguments = parser.parse_args(argv)
    try:
        config = ServerConfig.from_env()
    except ValueError as error:
        print(f"selene-mcp: {error}", file=sys.stderr)
        return 2
    overrides = {
        name: value
        for name, value in {
            "transport": arguments.transport,
            "host": arguments.host,
            "port": arguments.port,
            "data_dir": arguments.data_dir,
        }.items()
        if value is not None
    }
    config = replace(config, **overrides)
    try:
        datasets = load_datasets(config.data_dir)
    except (DatasetError, OSError) as error:
        print(f"selene-mcp: {error}", file=sys.stderr)
        return 2
    server = build_server(datasets)
    if config.transport == "stdio":
        server.run("stdio")
        return 0
    import uvicorn

    try:
        app = build_app(server, config.host, config.allowed_hosts, config.token)
    except ValueError as error:
        print(f"selene-mcp: {error}", file=sys.stderr)
        return 2
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
