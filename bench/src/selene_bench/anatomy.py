# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The audit of the algorithm: load, flow, anatomy of a computation, configurations. Pure.

It reads the metrics the service draws from the progress of the engine
(``selene_compute_*``, see ``services/api/README.md``) and the settings of each instance,
and answers, environment by environment:

- **flow**: computations running now and the slots; submissions accepted, refused because
  busy (the instance runs one computation at a time and has no queue: a refusal is a
  computation that waits on the caller's side), conflicts and replays; computations
  succeeded and failed, by reason; over 5 minutes, 1 hour and 24 hours;
- **live**: the stage the running computation is in, its shape, its sizes, its start and
  its iteration;
- **anatomy**: the typical duration (median and 95th percentile) of each stage of the
  algorithm, the Python function behind it and its expected cost;
- **iterations**: duration of one iteration by class of shape and of size, iterations a
  start needs, share of starts that converge, inner loops;
- **configuration**: the limits of the instance and the resources of its pod.

Every query aggregates over the environments (``by (cluster, namespace)``): their number
does not grow with the number of environments. Graphs come from range queries
(:data:`RANGES`). No series holds a job, a vote or an identifier: neither does anything here.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .config import Environment
from .prometheus import Sample, Series

__all__ = [
    "ANATOMY_QUERIES",
    "QUANTILE_WINDOWS",
    "RANGES",
    "RANGE_SECONDS",
    "RANGE_STEP_SECONDS",
    "STAGE_ORDER",
    "WINDOWS",
    "anatomy",
    "ranges",
]

NS = 'namespace=~"selene-.+"'
BY = "cluster, namespace"

WINDOWS = ("5m", "1h", "24h")
"""Windows of the counts of the flow."""

QUANTILE_WINDOWS = ("1h", "24h")
"""Windows of the typical durations."""

STAGE_ORDER = (
    "run",
    "start",
    "initialization",
    "spectral_embedding",
    "spectral_embedding_cached",
    "spectral_clustering",
    "iteration",
    "finish",
)
"""The stages of a run, in the order they happen."""

QUANTITIES = (
    "n_groups",
    "n_blocks",
    "n_voters",
    "n_items",
    "n_cells",
    "n_votes",
    "n_states",
    "n_scales",
    "n_starts",
    "max_iterations",
    "start",
    "iteration",
    "iterations_done",
    "started_at_seconds",
)


def _quantile(q: float, metric: str, window: str, by: str) -> str:
    return (
        f"histogram_quantile({q}, sum by ({BY}, {by}, le) "
        f"(rate({metric}_bucket{{{NS}}}[{window}])))"
    )


def _increase(metric: str, window: str, by: str, where: str = "") -> str:
    selector = f"{{{NS}{',' + where if where else ''}}}"
    return f"sum by ({BY}, {by}) (increase({metric}{selector}[{window}]))"


def _queries() -> dict[str, str]:
    queries: dict[str, str] = {
        "running": f"max by ({BY}) (selene_compute_busy{{{NS}}})",
        "slots": f"selene_compute_slots{{{NS}}}",
        "current_stage": f"selene_compute_current_stage{{{NS}}} == 1",
        "current": f"selene_compute_current{{{NS}}}",
        "stage_info": f"selene_compute_stage_info{{{NS}}}",
        "timeout": f"selene_worker_timeout_seconds{{{NS}}}",
        "cpu_limit": f"selene_worker_cpu_limit_seconds{{{NS}}}",
        "threads": f"selene_worker_threads{{{NS}}}",
        "memory_limit": f"selene_worker_memory_limit_bytes{{{NS}}}",
        "peak_rss": f"selene_worker_peak_rss_bytes{{{NS}}}",
        "pod_resources": (
            f"sum by ({BY}, resource, kind) (label_replace("
            f'kube_pod_container_resource_requests{{{NS},container="selene-api"}},'
            ' "kind", "request", "", "") or label_replace('
            f'kube_pod_container_resource_limits{{{NS},container="selene-api"}},'
            ' "kind", "limit", "", ""))'
        ),
        "iterations_rate_5m": (
            f"sum by ({BY}, model) (rate(selene_compute_iterations_total{{{NS}}}[5m]))"
        ),
    }
    for window in WINDOWS:
        queries[f"flow_submissions_{window}"] = _increase(
            "selene_submissions_total", window, "outcome"
        )
        queries[f"flow_jobs_{window}"] = _increase(
            "selene_jobs_finished_total", window, "state, reason"
        )
    for window in QUANTILE_WINDOWS:
        for q, name in ((0.5, "p50"), (0.95, "p95")):
            queries[f"stage_{name}_{window}"] = _quantile(
                q, "selene_compute_stage_seconds", window, "model, stage"
            )
            queries[f"iteration_{name}_{window}"] = _quantile(
                q, "selene_compute_iteration_seconds", window, "model, shape, size"
            )
            queries[f"job_{name}_{window}"] = _quantile(
                q, "selene_job_duration_seconds", window, "state"
            )
        queries[f"stage_count_{window}"] = _increase(
            "selene_compute_stage_seconds_count", window, "model, stage"
        )
        queries[f"iteration_count_{window}"] = _increase(
            "selene_compute_iteration_seconds_count", window, "model, shape, size"
        )
        queries[f"per_start_p50_{window}"] = _quantile(
            0.5, "selene_compute_iterations_per_start", window, "model"
        )
        queries[f"per_start_p95_{window}"] = _quantile(
            0.95, "selene_compute_iterations_per_start", window, "model"
        )
        queries[f"starts_{window}"] = _increase(
            "selene_compute_starts_total", window, "model, converged"
        )
        queries[f"loop_p50_{window}"] = _quantile(
            0.5, "selene_compute_inner_loop_seconds", window, "loop"
        )
        queries[f"loop_iterations_p95_{window}"] = _quantile(
            0.95, "selene_compute_inner_loop_iterations", window, "loop"
        )
        queries[f"runs_{window}"] = _increase(
            "selene_compute_runs_total", window, "model, shape, size"
        )
    return queries


ANATOMY_QUERIES: dict[str, str] = _queries()
"""Instant queries of the audit of the algorithm, sent once per refresh."""

RANGE_SECONDS = 6 * 3600
"""How far back the graphs go."""

RANGE_STEP_SECONDS = 120
"""The step of the graphs: 180 points over 6 hours."""

RANGES: dict[str, str] = {
    "busy": f"max by ({BY}) (selene_compute_busy{{{NS}}})",
    "submissions": (f"sum by ({BY}, outcome) (rate(selene_submissions_total{{{NS}}}[5m])) * 60"),
    "jobs": f"sum by ({BY}, state) (rate(selene_jobs_finished_total{{{NS}}}[5m])) * 60",
    "iterations": f"sum by ({BY}) (rate(selene_compute_iterations_total{{{NS}}}[5m]))",
    "iteration_p95": (
        f"histogram_quantile(0.95, sum by ({BY}, le) "
        f"(rate(selene_compute_iteration_seconds_bucket{{{NS}}}[15m])))"
    ),
    "job_p95": (
        f"histogram_quantile(0.95, sum by ({BY}, le) "
        f"(rate(selene_job_duration_seconds_bucket{{{NS}}}[15m])))"
    ),
}
"""Range queries of the graphs: per minute for counts, per second for iterations."""


class _Of:
    """The samples of the queries that belong to one environment."""

    def __init__(
        self, results: Mapping[str, Sequence[Sample]], env: Environment, failed: Iterable[str]
    ) -> None:
        self._results = results
        self._env = env
        self._failed = frozenset(failed)

    def read(self, name: str) -> bool:
        return name in self._results and name not in self._failed

    def of(self, name: str) -> list[Sample]:
        return [
            s
            for s in self._results.get(name, ())
            if s.labels.get("cluster") == self._env.cluster
            and s.labels.get("namespace") == self._env.namespace
        ]

    def one(self, name: str) -> float | None:
        values = [s.value for s in self.of(name) if _finite(s.value)]
        return max(values) if values else None

    def by(self, name: str, *labels: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for sample in self.of(name):
            if not _finite(sample.value):
                continue
            key = "/".join(sample.labels.get(label, "") for label in labels)
            out[key] = out.get(key, 0.0) + sample.value
        return out


def _finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def _counts(of: _Of, name: str, *labels: str) -> dict[str, float] | None:
    if not of.read(name):
        return None
    return {key: round(value, 3) for key, value in sorted(of.by(name, *labels).items())}


def _flow(of: _Of) -> dict[str, Any]:
    windows = {}
    for window in WINDOWS:
        submissions = _counts(of, f"flow_submissions_{window}", "outcome")
        jobs = _counts(of, f"flow_jobs_{window}", "state", "reason")
        succeeded = failed = None
        if jobs is not None:
            succeeded = sum(v for k, v in jobs.items() if k.startswith("succeeded/"))
            failed = sum(v for k, v in jobs.items() if k.startswith("failed/"))
        windows[window] = {
            "submissions": submissions,
            "waiting": None if submissions is None else submissions.get("busy", 0.0),
            "succeeded": succeeded,
            "failed": failed,
            "failed_by_reason": None
            if jobs is None
            else {k.split("/", 1)[1]: v for k, v in jobs.items() if k.startswith("failed/") and v},
        }
    return {
        "running": of.one("running"),
        "slots": of.one("slots"),
        "queue": "none: one computation at a time, a busy instance refuses with Retry-After",
        "windows": windows,
        "job_seconds": {
            window: {
                "p50": of.by(f"job_p50_{window}", "state").get("succeeded"),
                "p95": of.by(f"job_p95_{window}", "state").get("succeeded"),
            }
            for window in QUANTILE_WINDOWS
        },
    }


def _live(of: _Of) -> dict[str, Any]:
    stages = [s.labels.get("stage", "") for s in of.of("current_stage")]
    quantities = of.by("current", "quantity")
    running = bool(quantities.get("started_at_seconds"))
    return {
        "running": running,
        "stage": stages[0] if running and stages else None,
        "quantities": {q: quantities.get(q) for q in QUANTITIES} if running else {},
    }


def _code(of: _Of) -> dict[str, dict[str, dict[str, str]]]:
    out: dict[str, dict[str, dict[str, str]]] = {}
    for sample in of.of("stage_info"):
        model, stage = sample.labels.get("model", ""), sample.labels.get("stage", "")
        out.setdefault(model, {})[stage] = {
            "function": sample.labels.get("function", ""),
            "complexity": sample.labels.get("complexity", ""),
        }
    return out


def _stages(of: _Of, code: Mapping[str, Mapping[str, Mapping[str, str]]]) -> list[dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for window in QUANTILE_WINDOWS:
        for name in ("p50", "p95", "count"):
            query = f"stage_{name}_{window}"
            for key, value in of.by(query, "model", "stage").items():
                model, stage = key.split("/", 1)
                row = rows.setdefault((model, stage), {"model": model, "stage": stage})
                row[f"{name}_{window}"] = round(value, 6)
    for (model, stage), row in rows.items():
        described = code.get(model, {}).get(stage, {})
        row["function"] = described.get("function")
        row["complexity"] = described.get("complexity")
    order = {stage: index for index, stage in enumerate(STAGE_ORDER)}
    return sorted(rows.values(), key=lambda r: (r["model"], order.get(r["stage"], 99)))


def _iterations(of: _Of) -> dict[str, Any]:
    by_config: dict[tuple[str, str, str], dict[str, Any]] = {}
    for window in QUANTILE_WINDOWS:
        for name in ("p50", "p95", "count"):
            for key, value in of.by(f"iteration_{name}_{window}", "model", "shape", "size").items():
                model, shape, size = key.split("/", 2)
                row = by_config.setdefault(
                    (model, shape, size), {"model": model, "shape": shape, "size": size}
                )
                row[f"{name}_{window}"] = round(value, 6)
        for key, value in of.by(f"runs_{window}", "model", "shape", "size").items():
            model, shape, size = key.split("/", 2)
            row = by_config.setdefault(
                (model, shape, size), {"model": model, "shape": shape, "size": size}
            )
            row[f"runs_{window}"] = round(value, 3)
    per_start: dict[str, dict[str, Any]] = {}
    for window in QUANTILE_WINDOWS:
        starts = of.by(f"starts_{window}", "model", "converged")
        for key in {k.split("/")[0] for k in starts}:
            converged = starts.get(f"{key}/true", 0.0)
            total = converged + starts.get(f"{key}/false", 0.0)
            per_start.setdefault(key, {})[window] = {
                "starts": round(total, 3),
                "converged_share": round(converged / total, 4) if total else None,
                "iterations_p50": of.by(f"per_start_p50_{window}", "model").get(key),
                "iterations_p95": of.by(f"per_start_p95_{window}", "model").get(key),
            }
    loops = {
        window: {
            loop: {
                "seconds_p50": of.by(f"loop_p50_{window}", "loop").get(loop),
                "iterations_p95": of.by(f"loop_iterations_p95_{window}", "loop").get(loop),
            }
            for loop in sorted(
                set(of.by(f"loop_p50_{window}", "loop"))
                | set(of.by(f"loop_iterations_p95_{window}", "loop"))
            )
        }
        for window in QUANTILE_WINDOWS
    }
    return {
        "per_second_5m": of.by("iterations_rate_5m", "model"),
        "by_configuration": sorted(
            by_config.values(), key=lambda r: (r["model"], r["size"], r["shape"])
        ),
        "per_start": per_start,
        "inner_loops": loops,
    }


def _configuration(of: _Of) -> dict[str, Any]:
    resources = of.by("pod_resources", "resource", "kind")
    return {
        "slots": of.one("slots"),
        "timeout_seconds": of.one("timeout"),
        "cpu_limit_seconds": of.one("cpu_limit"),
        "threads": of.one("threads"),
        "memory_limit_bytes": of.one("memory_limit"),
        "last_peak_rss_bytes": of.one("peak_rss"),
        "pod": {key: value for key, value in sorted(resources.items())},
    }


def anatomy(
    results: Mapping[str, Sequence[Sample]],
    environments: Sequence[Environment],
    *,
    failed_queries: Iterable[str] = (),
) -> dict[str, dict[str, Any]]:
    """Return the audit of the algorithm of each environment, keyed by ``cluster/namespace``.

    ``instrumented`` is false while no service of the environment reports the progress of
    its computations (an image older than the progress pipe): the anatomy is then empty,
    not zero.
    """
    failed = tuple(failed_queries)
    out: dict[str, dict[str, Any]] = {}
    for env in environments:
        of = _Of(results, env, failed)
        code = _code(of)
        out[env.key] = {
            "instrumented": bool(of.of("timeout")) or bool(code),
            "flow": _flow(of),
            "live": _live(of),
            "stages": _stages(of, code),
            "iterations": _iterations(of),
            "configuration": _configuration(of),
            "code": code,
        }
    return out


def ranges(
    results: Mapping[str, Sequence[Series]], environments: Sequence[Environment]
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Return the graphs of each environment: for each range query, its series.

    A series keeps its distinguishing label (``outcome``, ``state``) as ``name`` and its
    points as ``[time, value]``, values that are not finite dropped.
    """
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for env in environments:
        graphs: dict[str, list[dict[str, Any]]] = {}
        for name, series in results.items():
            mine = [
                s
                for s in series
                if s.labels.get("cluster") == env.cluster
                and s.labels.get("namespace") == env.namespace
            ]
            graphs[name] = [
                {
                    "name": s.labels.get("outcome") or s.labels.get("state") or name,
                    "points": [[t, round(v, 6)] for t, v in s.points if _finite(v)],
                }
                for s in mine
            ]
        out[env.key] = graphs
    return out
