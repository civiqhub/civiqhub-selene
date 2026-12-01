# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""One refresh of the bench: every query of the audit, then the audit of their results.

A refresh sends the instant queries of the checks (:data:`~selene_bench.checks.QUERIES`)
and of the audit of the algorithm (:data:`~selene_bench.anatomy.ANATOMY_QUERIES`), then the
range queries of the graphs (:data:`~selene_bench.anatomy.RANGES`). A range query that
fails leaves its graph empty and never makes Prometheus count as unreachable: the route
that serves them may be absent while the instant queries work.
"""

import json
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from . import __version__
from .anatomy import ANATOMY_QUERIES, RANGE_SECONDS, RANGE_STEP_SECONDS, RANGES, anatomy, ranges
from .checks import QUERIES, audit
from .config import Environment
from .prometheus import PrometheusError, Sample, Series

__all__ = ["Auditor"]

log = logging.getLogger("selene_bench")


class Querier(Protocol):
    def query(self, expression: str, *, at: float | None = None) -> list[Sample]: ...

    def query_range(
        self, expression: str, *, start: float, end: float, step: float
    ) -> list[Series]: ...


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
        algorithm_results: dict[str, list[Sample]] = {}
        algorithm_failed: dict[str, str] = {}
        if reachable:
            for name, expression in ANATOMY_QUERIES.items():
                try:
                    algorithm_results[name] = self.client.query(expression, at=now)
                except PrometheusError as error:
                    algorithm_failed[name] = str(error)
        graphs: dict[str, list[Series]] = {}
        graphs_failed: dict[str, str] = {}
        if reachable:
            start = now - RANGE_SECONDS
            for name, expression in RANGES.items():
                try:
                    graphs[name] = self.client.query_range(
                        expression, start=start, end=now, step=RANGE_STEP_SECONDS
                    )
                except PrometheusError as error:
                    graphs_failed[name] = str(error)
        by_env = anatomy(algorithm_results, self.environments, failed_queries=algorithm_failed)
        series = ranges(graphs, self.environments)
        for env, entry in zip(self.environments, report["environments"], strict=True):
            entry["key"] = env.key
            entry["anatomy"] = by_env[env.key]
            entry["graphs"] = series[env.key]
        report["failed_algorithm_queries"] = sorted(algorithm_failed)
        report["graphs"] = {
            "available": reachable and not graphs_failed,
            "failed": sorted(graphs_failed),
            "range_seconds": RANGE_SECONDS,
            "step_seconds": RANGE_STEP_SECONDS,
        }
        if not reachable:
            report["status"] = "unknown"
        report["prometheus"] = "up" if reachable else "unreachable"
        report["generated_at"] = now
        report["refreshed_in_seconds"] = round(self.clock() - now, 3)
        report["bench_version"] = __version__
        for event, failures in (
            ("queries_failed", failed),
            ("algorithm_queries_failed", algorithm_failed),
            ("range_queries_failed", graphs_failed),
        ):
            if failures:
                log.warning(
                    json.dumps(
                        {"event": event, "count": len(failures), "first": min(failures.items())}
                    )
                )
        return report
