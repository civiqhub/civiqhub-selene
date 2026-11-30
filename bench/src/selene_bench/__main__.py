# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Run the bench: ``python -m selene_bench``, configured by ``SELENE_BENCH_*`` only."""

import json
import logging
import sys

import uvicorn

from .app import create_app
from .config import ConfigError, Settings
from .prometheus import PrometheusClient
from .snapshot import Auditor


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    try:
        settings = Settings.from_environment()
    except ConfigError as error:
        print(json.dumps({"event": "config_error", "error": str(error)}), file=sys.stderr)
        return 2
    client = PrometheusClient(
        settings.prometheus_url,
        user=settings.prometheus_user,
        password_file=settings.prometheus_password_file,
        ca_file=settings.prometheus_ca_file,
        timeout=settings.timeout_seconds,
    )
    auditor = Auditor(client, settings.environments)
    app = create_app(auditor, refresh_seconds=settings.refresh_seconds)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        proxy_headers=False,
        server_header=False,
        date_header=False,
        access_log=False,
        log_config=None,
        timeout_graceful_shutdown=5,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
