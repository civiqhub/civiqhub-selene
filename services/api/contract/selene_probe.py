# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Active probe of a deployed SELENE service: the contract suite, again and again. TEST ONLY data.

It runs next to the service, in the same namespace and from the same image, and replays
the consumer suite of contract v1 (:func:`selene_contract.run_check`) at a fixed
interval. The suite includes the synthetic reference computations of the fixtures, so
each run also says whether the deployed engine still gives the reference results. The
outcome is served as Prometheus metrics on their own port, for the collector of the
cluster; the selene-bench reads them from the central Prometheus. The service stays
private: nothing outside the namespace ever calls it.

The probe shares the service with its real caller, the backend, and the service runs one
computation at a time. A run therefore starts only when ``GET /v1/service`` says the
service accepts a computation, and a run whose computation is refused as busy is counted
as ``busy``, not as a failure: it is tried again after ``--busy-retry`` seconds.

Every label has a closed set of values: the names of the checks of the suite, the names
of the references and the outcomes below. No label nor log line carries a job, a key, a
vote, a pseudonym or a membership; the log of a run names the checks that failed and why.

Command, from the root of the repository::

    python services/api/contract/selene_probe.py --url https://selene-api:8443 \\
        --ca-file ca.pem --token-file token --metrics-port 9465

``--once`` runs the suite once, prints the report and exits 0 only if it passed.
"""

import argparse
import hashlib
import json
import logging
import pathlib
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Info, start_http_server

import selene_contract

__all__ = [
    "CHECKS",
    "OUTCOMES",
    "REFERENCES",
    "Probe",
    "ProbeMetrics",
    "RunReport",
    "classify",
    "reference_fingerprints",
]

CHECKS = (
    "probes",
    "service-info",
    "refuses-missing-token",
    "refuses-wrong-token",
    "refuses-malformed",
    "refuses-invalid",
    "unknown-job",
    "computation",
    "refuses-invalid-scales",
    "computation-scales",
    "refuses-invalid-regime",
    "computation-regime",
    "refuses-invalid-regime-2",
    "computation-regime-2",
    "explained-absence",
    "deletion",
)
"""The checks of the consumer suite of contract v1, the only values of the label ``check``."""

REFERENCES = {
    "coclustering-single-1": "computation",
    "coclustering-single-2": "computation-scales",
    "regime-histogram-1": "computation-regime",
    "regime-histogram-2": "computation-regime-2",
}
"""Each reference of the fixtures, and the check of the suite that computes and compares it."""

OUTCOMES = ("passed", "failed", "busy", "unreachable")
"""The outcomes of a run: every check passed, one failed, the service was busy, or it could
not be reached (no answer, or ``GET /v1/service`` not 200)."""

REFERENCE_MANIFEST = selene_contract.FIXTURES / "references.sha256"
"""The pinned SHA-256 of each ``<reference>/reference.expected.json``, ``sha256sum`` format."""

LOG = logging.getLogger("selene_probe")


def reference_fingerprints(
    fixtures: pathlib.Path = selene_contract.FIXTURES,
) -> dict[str, str]:
    """Return ``sha256:<hex>`` of the expected result of each reference, by reference name.

    The fingerprint is the SHA-256 of the bytes of ``reference.expected.json``: the same
    file in the image, in the repository at the commit of the image, and in the manifest
    ``references.sha256`` that a change of a reference must update explicitly.
    """
    return {
        name: "sha256:"
        + hashlib.sha256((fixtures / name / "reference.expected.json").read_bytes()).hexdigest()
        for name in REFERENCES
    }


@dataclass(frozen=True)
class RunReport:
    """What one run of the probe found."""

    outcome: str
    started: float
    seconds: float
    checks: Sequence[Mapping[str, Any]] = field(default_factory=tuple)

    def as_log(self) -> dict[str, Any]:
        """Return the report for the log: outcome, timing and the failed checks only."""
        failed = [
            {"check": check["name"], "problem": check.get("problem", "")}
            for check in self.checks
            if not check["passed"]
        ]
        return {
            "event": "probe_run",
            "outcome": self.outcome,
            "seconds": round(self.seconds, 3),
            "checks": len(self.checks),
            "failed": failed,
        }


def _is_busy(check: Mapping[str, Any]) -> bool:
    return not check["passed"] and "(busy)" in str(check.get("problem", ""))


def classify(checks: Sequence[Mapping[str, Any]]) -> str:
    """Return the outcome of a run from the reports of its checks.

    A run is ``busy`` when every failed check was refused because the service was busy
    with another computation: the probe never takes the slot from the backend.
    """
    failed = [check for check in checks if not check["passed"]]
    if not failed:
        return "passed"
    if all(_is_busy(check) or check["name"] == "deletion" for check in failed) and any(
        _is_busy(check) for check in failed
    ):
        return "busy"
    return "failed"


class ProbeMetrics:
    """The metrics of the probe, in a registry of their own."""

    def __init__(self, fingerprints: Mapping[str, str]) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        registry = self.registry
        self.references = Info(
            "selene_probe_reference",
            "SHA-256 of the expected result of each reference the probe compares with.",
            registry=registry,
        )
        self.references.info(
            {name.replace("-", "_"): value for name, value in sorted(fingerprints.items())}
        )
        self.interval = Gauge(
            "selene_probe_interval_seconds",
            "Seconds between two runs of the suite.",
            registry=registry,
        )
        self.runs = Counter(
            "selene_probe_runs",
            "Runs of the suite by outcome: passed, failed, busy, unreachable.",
            ["outcome"],
            registry=registry,
        )
        self.contract_ok = Gauge(
            "selene_probe_contract_ok",
            "1 when the last completed run passed every check of contract v1, 0 when one failed.",
            registry=registry,
        )
        self.check_passed = Gauge(
            "selene_probe_check_passed",
            "1 when the check passed in the last completed run, 0 when it failed.",
            ["check"],
            registry=registry,
        )
        self.reference_match = Gauge(
            "selene_probe_reference_match",
            "1 when the last computation of the reference gave its expected result.",
            ["reference"],
            registry=registry,
        )
        self.duration = Gauge(
            "selene_probe_duration_seconds",
            "Duration of the last completed run.",
            registry=registry,
        )
        self.last_run = Gauge(
            "selene_probe_last_run_timestamp_seconds",
            "Unix time of the start of the last run, whatever its outcome.",
            registry=registry,
        )
        self.last_completed = Gauge(
            "selene_probe_last_completed_timestamp_seconds",
            "Unix time of the start of the last run that completed (passed or failed).",
            registry=registry,
        )
        self.last_success = Gauge(
            "selene_probe_last_success_timestamp_seconds",
            "Unix time of the start of the last run that passed every check.",
            registry=registry,
        )
        for outcome in OUTCOMES:
            self.runs.labels(outcome=outcome)

    def record(self, report: RunReport) -> None:
        """Record one run."""
        self.runs.labels(outcome=report.outcome).inc()
        self.last_run.set(report.started)
        if report.outcome not in ("passed", "failed"):
            return
        self.last_completed.set(report.started)
        self.duration.set(report.seconds)
        self.contract_ok.set(1 if report.outcome == "passed" else 0)
        found = {check["name"]: bool(check["passed"]) for check in report.checks}
        for name in CHECKS:
            if name in found:
                self.check_passed.labels(check=name).set(1 if found[name] else 0)
        for reference, check in REFERENCES.items():
            if check in found:
                self.reference_match.labels(reference=reference).set(1 if found[check] else 0)
        if report.outcome == "passed":
            self.last_success.set(report.started)

    def serve(self, host: str, port: int) -> Any:
        """Serve the metrics on ``host:port`` from a background thread."""
        return start_http_server(port, addr=host, registry=self.registry)


class Probe:
    """Runs the suite against one service and records each run.

    Args:
        client: A client of the service, with the token of the probe.
        metrics: Where each run is recorded.
        check: The suite, :func:`selene_contract.run_check` by default (a test replaces it).
        wait_timeout: Seconds allowed to each computation of the suite.
        clock: Wall clock, for the timestamps.
    """

    def __init__(
        self,
        client: selene_contract.SeleneClient,
        metrics: ProbeMetrics,
        *,
        check: Callable[..., list[dict[str, Any]]] = selene_contract.run_check,
        wait_timeout: float = 300.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.client = client
        self.metrics = metrics
        self.check = check
        self.wait_timeout = wait_timeout
        self.clock = clock

    def _accepting(self) -> bool | None:
        """Whether the service accepts a computation now; ``None`` when unreachable."""
        try:
            answer = self.client.service()
        except OSError:
            return None
        if answer.status != 200 or not isinstance(answer.body, dict):
            return None
        capacity = answer.body.get("capacity")
        return bool(isinstance(capacity, dict) and capacity.get("accepting"))

    def run_once(self) -> RunReport:
        """Run the suite once, unless the service is busy or unreachable, and record it."""
        started = self.clock()
        began = time.monotonic()
        accepting = self._accepting()
        if accepting is None:
            report = RunReport("unreachable", started, time.monotonic() - began)
        elif not accepting:
            report = RunReport("busy", started, time.monotonic() - began)
        else:
            checks = self.check(self.client, wait_timeout=self.wait_timeout)
            report = RunReport(classify(checks), started, time.monotonic() - began, checks)
        self.metrics.record(report)
        LOG.info(json.dumps(report.as_log(), sort_keys=True))
        return report

    def run_forever(self, stop: threading.Event, *, interval: float, busy_retry: float) -> None:
        """Run the suite every ``interval`` seconds until ``stop`` is set.

        After a ``busy`` or ``unreachable`` run, the next one starts after ``busy_retry``
        seconds, never later than the interval.
        """
        self.metrics.interval.set(interval)
        while not stop.is_set():
            report = self.run_once()
            pause = interval if report.outcome in ("passed", "failed") else busy_retry
            stop.wait(min(pause, interval))


def _token(path: str) -> str:
    return pathlib.Path(path).read_text("utf-8").strip().splitlines()[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Active probe of a SELENE service, contract v1.")
    parser.add_argument("--url", required=True, help="https://host:port of the service")
    parser.add_argument("--ca-file", help="PEM bundle that signs the server certificate")
    parser.add_argument("--token-file", required=True, help="file whose first line is the token")
    parser.add_argument("--allow-insecure-http", action="store_true")
    parser.add_argument("--metrics-host", default="0.0.0.0", help="address of the metrics port")
    parser.add_argument("--metrics-port", type=int, default=9465)
    parser.add_argument("--interval", type=float, default=900.0, help="seconds between runs")
    parser.add_argument(
        "--busy-retry", type=float, default=60.0, help="seconds before a new try when busy"
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for a job")
    parser.add_argument("--once", action="store_true", help="run once, print, exit")
    arguments = parser.parse_args(argv)
    if arguments.interval < 60 or arguments.busy_retry < 1:
        parser.error("--interval is at least 60 seconds and --busy-retry at least 1")

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    client = selene_contract.SeleneClient(
        arguments.url,
        _token(arguments.token_file),
        ca_file=arguments.ca_file,
        allow_insecure_http=arguments.allow_insecure_http,
    )
    fingerprints = reference_fingerprints()
    metrics = ProbeMetrics(fingerprints)
    probe = Probe(client, metrics, wait_timeout=arguments.timeout)
    if arguments.once:
        report = probe.run_once()
        print(json.dumps({**report.as_log(), "references": fingerprints}, indent=2))
        return 0 if report.outcome == "passed" else 1

    server, _thread = metrics.serve(arguments.metrics_host, arguments.metrics_port)
    stop = threading.Event()

    def _stop(_signal: int, _frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    LOG.info(
        json.dumps(
            {"event": "probe_started", "interval": arguments.interval, "references": fingerprints},
            sort_keys=True,
        )
    )
    try:
        probe.run_forever(stop, interval=arguments.interval, busy_retry=arguments.busy_retry)
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
