# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Metrics of the service, in the Prometheus text format, on their own port.

They are served on ``SELENE_METRICS_PORT``, never on the application port, for the
collector of the cluster only. Every label has a closed set of values: kind, state,
reason, outcome, route template, method and status. No label carries a job, a project,
a voter, a key or a token.

Signals an operator reads without looking at any data:

- the server is alive and ready: ``selene_ready``;
- a computation runs: ``selene_compute_busy`` (a busy service is healthy);
- submissions refused because busy: ``selene_submissions_total{outcome="busy"}``;
- failed computations and why: ``selene_jobs_finished_total{state="failed",reason=...}``;
- stopped processes: ``selene_worker_stops_total{reason=...}``;
- memory of the last computation: ``selene_worker_peak_rss_bytes``, to compare with
  ``selene_worker_memory_limit_bytes``;
- a token file without valid token: ``selene_token_usable == 0``;
- versions: ``selene_build_info``.

Signals of the algorithm, from the progress the computation process reports
(:mod:`selene_api.progress`):

- the duration of each stage, by model: ``selene_compute_stage_seconds{model,stage}``
  (``run``, ``start``, ``initialization``, ``spectral_embedding``,
  ``spectral_embedding_cached``, ``spectral_clustering``, ``finish``);
- the duration of one iteration, by model, class of shape and class of size:
  ``selene_compute_iteration_seconds{model,shape,size}``;
- iterations a start needs, and whether it converged:
  ``selene_compute_iterations_per_start{model,converged}``,
  ``selene_compute_starts_total{model,converged}``;
- inner loops: ``selene_compute_inner_loop_iterations{loop}``,
  ``selene_compute_inner_loop_seconds{loop}``;
- where the running computation stands: ``selene_compute_current_stage{stage}`` (1 for
  the stage running), ``selene_compute_current{quantity}`` (shape, sizes, start,
  iteration; all 0 when idle);
- the function behind each stage and its cost: ``selene_compute_stage_info``;
- the settings of the computation process: ``selene_worker_timeout_seconds``,
  ``selene_worker_cpu_limit_seconds``, ``selene_worker_threads``.
"""

import threading
from typing import Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Info,
    ProcessCollector,
    start_http_server,
)

__all__ = [
    "DURATION_BUCKETS",
    "ITERATION_BUCKETS",
    "ITERATION_COUNT_BUCKETS",
    "STAGE_BUCKETS",
    "Metrics",
]

DURATION_BUCKETS = (0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0)
"""Buckets of the computation duration, in seconds."""

STAGE_BUCKETS = (0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0, 1800.0)
"""Buckets of the duration of a stage of the algorithm, in seconds."""

ITERATION_BUCKETS = (0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 30.0)
"""Buckets of the duration of one iteration, in seconds."""

ITERATION_COUNT_BUCKETS = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000)
"""Buckets of a number of iterations."""


class Metrics:
    """The metrics of one instance, in a registry of their own."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        registry = self.registry
        ProcessCollector(registry=registry)
        self.build = Info("selene_build", "Versions of this instance.", registry=registry)
        self.ready = Gauge(
            "selene_ready", "1 when the instance receives requests.", registry=registry
        )
        self.slots = Gauge("selene_compute_slots", "Computations run at a time.", registry=registry)
        self.busy = Gauge("selene_compute_busy", "1 while a computation runs.", registry=registry)
        self.retained = Gauge(
            "selene_jobs_retained", "Jobs held in memory, running or finished.", registry=registry
        )
        self.submissions = Counter(
            "selene_submissions",
            "Submissions by outcome: accepted, replayed, conflict, busy, refused, not_ready.",
            ["kind", "outcome"],
            registry=registry,
        )
        self.finished = Counter(
            "selene_jobs_finished",
            "Finished computations by state and reason.",
            ["kind", "state", "reason"],
            registry=registry,
        )
        self.duration = Histogram(
            "selene_job_duration_seconds",
            "Duration of a computation, from its start to its end.",
            ["kind", "state"],
            buckets=DURATION_BUCKETS,
            registry=registry,
        )
        self.worker_peak_rss = Gauge(
            "selene_worker_peak_rss_bytes",
            "Peak resident memory of the last computation process that answered.",
            registry=registry,
        )
        self.worker_memory_limit = Gauge(
            "selene_worker_memory_limit_bytes",
            "Address-space limit of a computation process.",
            registry=registry,
        )
        self.worker_stops = Counter(
            "selene_worker_stops",
            "Computation processes stopped by the server: timeout, result_too_large, cancelled.",
            ["reason"],
            registry=registry,
        )
        self.requests = Counter(
            "selene_http_requests",
            "HTTP requests by route template, method and status.",
            ["route", "method", "status"],
            registry=registry,
        )
        self.token_usable = Gauge(
            "selene_token_usable", "1 when the token file holds a valid token.", registry=registry
        )
        self.tls_reloads = Counter(
            "selene_tls_reloads", "Reloads of the server certificate.", registry=registry
        )
        self.tls_reload_failures = Counter(
            "selene_tls_reload_failures",
            "Certificate files that could not be loaded; the previous certificate stays.",
            registry=registry,
        )
        self.stage_duration = Histogram(
            "selene_compute_stage_seconds",
            "Duration of a stage of the algorithm, by model.",
            ["model", "stage"],
            buckets=STAGE_BUCKETS,
            registry=registry,
        )
        self.iteration_duration = Histogram(
            "selene_compute_iteration_seconds",
            "Duration of one iteration, by model, class of shape (QxL) and class of size (cells).",
            ["model", "shape", "size"],
            buckets=ITERATION_BUCKETS,
            registry=registry,
        )
        self.iterations_per_start = Histogram(
            "selene_compute_iterations_per_start",
            "Iterations a start ran, by model and convergence.",
            ["model", "converged"],
            buckets=ITERATION_COUNT_BUCKETS,
            registry=registry,
        )
        self.compute_starts = Counter(
            "selene_compute_starts",
            "Starts run, by model and convergence.",
            ["model", "converged"],
            registry=registry,
        )
        self.compute_runs = Counter(
            "selene_compute_runs",
            "Runs of the algorithm started, by model, class of shape and class of size.",
            ["model", "shape", "size"],
            registry=registry,
        )
        self.compute_iterations = Counter(
            "selene_compute_iterations",
            "Iterations run, by model.",
            ["model"],
            registry=registry,
        )
        self.inner_loop_iterations = Histogram(
            "selene_compute_inner_loop_iterations",
            "Iterations of an inner loop, by loop.",
            ["loop"],
            buckets=ITERATION_COUNT_BUCKETS,
            registry=registry,
        )
        self.inner_loop_duration = Histogram(
            "selene_compute_inner_loop_seconds",
            "Duration of an inner loop, by loop.",
            ["loop"],
            buckets=ITERATION_BUCKETS,
            registry=registry,
        )
        self.compute_stage = Gauge(
            "selene_compute_current_stage",
            "1 for the stage the running computation is in, 0 for the others.",
            ["stage"],
            registry=registry,
        )
        self.compute_current = Gauge(
            "selene_compute_current",
            "Shape, sizes and position of the running computation; 0 when idle.",
            ["quantity"],
            registry=registry,
        )
        self.stage_info = Gauge(
            "selene_compute_stage_info",
            "The Python function behind each stage of a model and its cost; always 1.",
            ["model", "stage", "function", "complexity"],
            registry=registry,
        )
        self.worker_timeout = Gauge(
            "selene_worker_timeout_seconds",
            "Time limit of a computation.",
            registry=registry,
        )
        self.worker_cpu_limit = Gauge(
            "selene_worker_cpu_limit_seconds",
            "CPU-time limit of a computation process.",
            registry=registry,
        )
        self.worker_threads = Gauge(
            "selene_worker_threads",
            "Threads of the numerical libraries in a computation process.",
            registry=registry,
        )
        self._server: Any = None
        self._thread: threading.Thread | None = None

    def serve(self, host: str, port: int) -> None:
        """Serve the metrics on ``host:port`` from a background thread."""
        self._server, self._thread = start_http_server(port, addr=host, registry=self.registry)

    def close(self) -> None:
        """Stop serving the metrics."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
