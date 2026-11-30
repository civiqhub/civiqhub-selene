# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""One refresh of the bench: every query of the audit, then the audit of their results."""

import json
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from . import __version__
from .checks import QUERIES, audit
from .config import Environment
from .prometheus import PrometheusError, Sample

__all__ = ["Auditor"]

log = logging.getLogger("selene_bench")


class Querier(Protocol):
    def query(self, expression: str, *, at: float | None = None) -> list[Sample]: ...


class Auditor:
    """Sends :data:`QUERIES` at one instant and returns the snapshot shown to every viewer."""

    def __init__(
        self,
        client: Querier,
        environments: Sequence[Environment],
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.client = client
        self.environments = tuple(environments)
        self.clock = clock

    def run(self) -> dict[str, Any]:
        now = self.clock()
        results: dict[str, list[Sample]] = {}
        failed: dict[str, str] = {}
        for name, expression in QUERIES.items():
            try:
                results[name] = self.client.query(expression, at=now)
            except PrometheusError as error:
                failed[name] = str(error)
        report = audit(results, self.environments, now=now, failed_queries=failed)
        reachable = len(failed) < len(QUERIES)
        if not reachable:
            report["status"] = "unknown"
        report["prometheus"] = "up" if reachable else "unreachable"
        report["generated_at"] = now
        report["refreshed_in_seconds"] = round(self.clock() - now, 3)
        report["bench_version"] = __version__
        if failed:
            log.warning(
                json.dumps(
                    {"event": "queries_failed", "count": len(failed), "first": min(failed.items())}
                )
            )
        return report
