# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The audit itself: the queries the bench sends and the checks it draws from them. Pure.

Every check reads series that the service (``selene_*``), its active probe
(``selene_probe_*``) and kube-state-metrics publish, as the collector of each cluster pushes
them to the central Prometheus with the label ``cluster``. An environment is the pair
(cluster, namespace). A check is ``pass``, ``warn``, ``fail``, ``unknown`` (no series to
judge from) or ``info`` (a fact, not a verdict). No series holds a job, a key, a vote, a
pseudonym or a membership: neither does anything here.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .config import Environment
from .prometheus import Sample

__all__ = ["QUERIES", "STATUSES", "Check", "audit", "worst"]

NS = 'namespace=~"selene-.+"'

QUERIES: dict[str, str] = {
    "api_up": f'up{{job="satellite-apps",service="selene-api",{NS}}}',
    "probe_up": f'up{{job="satellite-apps",service="selene-probe",{NS}}}',
    "ready": f"selene_ready{{{NS}}}",
    "token": f"selene_token_usable{{{NS}}}",
    "busy": f"selene_compute_busy{{{NS}}}",
    "build": f"selene_build_info{{{NS}}}",
    "tls_failures_1h": (
        f"sum by (cluster, namespace) (increase(selene_tls_reload_failures_total{{{NS}}}[1h]))"
    ),
    "failed_1h": (
        "sum by (cluster, namespace, reason) (increase(selene_jobs_finished_total"
        f'{{{NS},state="failed",reason!~"engine_error|interrupted"}}[1h]))'
    ),
    "memory_ratio": (
        f"max by (cluster, namespace) (selene_worker_peak_rss_bytes{{{NS}}}"
        f" / selene_worker_memory_limit_bytes{{{NS}}})"
    ),
    "contract_ok": f"selene_probe_contract_ok{{{NS}}}",
    "check_passed": f"selene_probe_check_passed{{{NS}}}",
    "reference_match": f"selene_probe_reference_match{{{NS}}}",
    "reference_info": f"selene_probe_reference_info{{{NS}}}",
    "probe_interval": f"selene_probe_interval_seconds{{{NS}}}",
    "probe_last_completed": f"selene_probe_last_completed_timestamp_seconds{{{NS}}}",
    "probe_last_success": f"selene_probe_last_success_timestamp_seconds{{{NS}}}",
    "probe_runs_24h": (
        f"sum by (cluster, namespace, outcome) (increase(selene_probe_runs_total{{{NS}}}[24h]))"
    ),
    "submissions_24h": (
        f"sum by (cluster, namespace, outcome) (increase(selene_submissions_total{{{NS}}}[24h]))"
    ),
    "jobs_24h": (
        f"sum by (cluster, namespace, state) (increase(selene_jobs_finished_total{{{NS}}}[24h]))"
    ),
    "duration_p95_24h": (
        "histogram_quantile(0.95, sum by (cluster, namespace, le) "
        f'(rate(selene_job_duration_seconds_bucket{{{NS},state="succeeded"}}[24h])))'
    ),
    "images": f'kube_pod_container_info{{{NS},container=~"selene-api|probe"}}',
    "restarts_24h": (
        "sum by (cluster, namespace, container) "
        f"(increase(kube_pod_container_status_restarts_total{{{NS}}}[24h]))"
    ),
    "acceptance_failed": f'kube_job_status_failed{{{NS},job_name="selene-acceptance"}}',
}
"""Instant queries, sent once per refresh whatever the number of viewers."""

STATUSES = ("fail", "warn", "unknown", "pass", "info")
"""From the worst to the best; ``info`` never lowers a verdict."""

MEMORY_WARN = 0.85
"""The share of the memory limit of a computation above which the bench warns (as the alert)."""


@dataclass(frozen=True)
class Check:
    """One verdict of the audit."""

    id: str
    title: str
    status: str
    detail: str
    facts: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "detail": self.detail,
            "facts": dict(self.facts),
        }


def worst(statuses: Iterable[str]) -> str:
    """The worst status of ``statuses``, ``info`` ignored; ``pass`` when nothing is judged."""
    judged = [s for s in statuses if s != "info"]
    return min(judged, key=STATUSES.index) if judged else "pass"


UNREAD = "Prometheus did not answer this query: no verdict."


class _Series:
    """The samples of one query that belong to one environment."""

    def __init__(
        self,
        results: Mapping[str, Sequence[Sample]],
        env: Environment,
        failed: Iterable[str] = (),
    ) -> None:
        self._results = results
        self._env = env
        self._failed = frozenset(failed)

    def unread(self, name: str) -> bool:
        """Prometheus did not answer ``name``: its absence of series proves nothing."""
        return name in self._failed or name not in self._results

    def of(self, name: str) -> list[Sample]:
        return [
            s
            for s in self._results.get(name, ())
            if s.labels.get("cluster") == self._env.cluster
            and s.labels.get("namespace") == self._env.namespace
        ]

    def one(self, name: str) -> float | None:
        values = [s.value for s in self.of(name)]
        return max(values) if values else None

    def by(self, name: str, label: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in self.of(name):
            key = s.labels.get(label, "")
            out[key] = out.get(key, 0.0) + s.value
        return out


def _flag(
    series: _Series, name: str, *, cid: str, title: str, ok: str, bad: str, missing: str
) -> Check:
    value = series.one(name)
    if value is None:
        return Check(cid, title, "unknown", missing)
    return Check(cid, title, "pass" if value >= 1 else "fail", ok if value >= 1 else bad)


def _digest(image_id: str) -> str:
    return image_id.rsplit("@", 1)[-1] if "@" in image_id else image_id


def _environment_checks(series: _Series, now: float) -> list[Check]:
    checks = [
        _flag(
            series,
            "api_up",
            cid="SB-V1",
            title="Service metrics scraped",
            ok="The collector reaches selene-api:9464.",
            bad="The collector cannot scrape selene-api: the pod is down or the network blocks it.",
            missing='No series up{service="selene-api"}: the scrape is not configured here.',
        ),
        _flag(
            series,
            "ready",
            cid="SB-V2",
            title="Service ready",
            ok="selene_ready is 1: the service receives requests.",
            bad="selene_ready is 0: the service refuses requests.",
            missing="No selene_ready series.",
        ),
        _flag(
            series,
            "token",
            cid="SB-V3",
            title="Machine token usable",
            ok="The token file holds a valid token.",
            bad="The token file holds no valid token: every caller is refused.",
            missing="No selene_token_usable series.",
        ),
    ]
    tls = series.one("tls_failures_1h")
    checks.append(
        Check("SB-V4", "Certificate reloads", "unknown", "No series of certificate reloads.")
        if tls is None
        else Check(
            "SB-V4",
            "Certificate reloads",
            "pass" if tls < 0.5 else "warn",
            "No failed reload in the last hour."
            if tls < 0.5
            else f"{tls:.0f} failed reload(s) in the last hour: the previous certificate is kept.",
        )
    )

    probe_up = series.one("probe_up")
    contract = series.one("contract_ok")
    last_completed = series.one("probe_last_completed") or 0.0
    interval = series.one("probe_interval") or 900.0
    if probe_up is None:
        checks.append(
            Check("SB-C1", "Contract v1 (active probe)", "unknown", "The probe is not scraped.")
        )
    elif probe_up < 1:
        checks.append(Check("SB-C1", "Contract v1 (active probe)", "fail", "The probe is down."))
    elif last_completed <= 0 or contract is None:
        checks.append(
            Check(
                "SB-C1",
                "Contract v1 (active probe)",
                "unknown",
                "The probe has not completed a run yet.",
            )
        )
    else:
        failed = sorted(name for name, v in series.by("check_passed", "check").items() if v < 1)
        checks.append(
            Check(
                "SB-C1",
                "Contract v1 (active probe)",
                "pass" if contract >= 1 else "fail",
                "Every check of the consumer suite passed in the last run."
                if contract >= 1
                else f"Failed checks: {', '.join(failed) or 'see the probe log'}.",
                {"failed_checks": failed},
            )
        )

    matches = series.by("reference_match", "reference")
    fingerprints: dict[str, str] = {}
    for sample in series.of("reference_info"):
        for key, value in sample.labels.items():
            if key.startswith("coclustering_single_"):
                fingerprints[key.replace("_", "-")] = value
    if not matches:
        checks.append(Check("SB-C2", "Reference results", "unknown", "No reference computed yet."))
    else:
        wrong = sorted(name for name, v in matches.items() if v < 1)
        checks.append(
            Check(
                "SB-C2",
                "Reference results",
                "fail" if wrong else "pass",
                f"Differs from the reference: {', '.join(wrong)}."
                if wrong
                else f"{len(matches)} reference computation(s) match their expected result.",
                {"references": fingerprints, "matches": matches},
            )
        )

    if last_completed <= 0:
        checks.append(Check("SB-C3", "Probe freshness", "unknown", "No completed run yet."))
    else:
        age = max(0.0, now - last_completed)
        late = age > 2 * interval + 300
        checks.append(
            Check(
                "SB-C3",
                "Probe freshness",
                "warn" if late else "pass",
                f"Last completed run {age / 60:.0f} min ago (every {interval / 60:.0f} min).",
                {"age_seconds": round(age), "interval_seconds": interval},
            )
        )

    failed_1h = {k: v for k, v in series.by("failed_1h", "reason").items() if v >= 0.5}
    checks.append(
        Check("SB-H1", "Failed computations (1 h)", "unknown", UNREAD)
        if series.unread("failed_1h")
        else Check(
            "SB-H1",
            "Failed computations (1 h)",
            "fail" if failed_1h else "pass",
            ", ".join(f"{reason}: {count:.0f}" for reason, count in sorted(failed_1h.items()))
            if failed_1h
            else "No computation failed in the last hour (refused inputs and stops excluded).",
            {"by_reason": failed_1h},
        )
    )
    ratio = series.one("memory_ratio")
    checks.append(
        Check("SB-H2", "Memory of the last computation", "unknown", "No computation measured yet.")
        if ratio is None
        else Check(
            "SB-H2",
            "Memory of the last computation",
            "warn" if ratio > MEMORY_WARN else "pass",
            f"{ratio:.0%} of the limit of a computation process.",
            {"ratio": ratio},
        )
    )
    restarts = {k: v for k, v in series.by("restarts_24h", "container").items() if v >= 0.5}
    checks.append(
        Check("SB-H3", "Container restarts (24 h)", "unknown", UNREAD)
        if series.unread("restarts_24h")
        else Check(
            "SB-H3",
            "Container restarts (24 h)",
            "warn" if restarts else "pass",
            ", ".join(f"{c}: {n:.0f}" for c, n in sorted(restarts.items()))
            if restarts
            else "No restart in 24 hours.",
        )
    )
    acceptance = series.one("acceptance_failed")
    checks.append(
        Check("SB-H4", "Deployment acceptance", "unknown", "No acceptance Job seen.")
        if acceptance is None
        else Check(
            "SB-H4",
            "Deployment acceptance",
            "fail" if acceptance >= 1 else "pass",
            "The PostSync acceptance Job failed: the digest is not accepted."
            if acceptance >= 1
            else "The PostSync acceptance of the deployed digest passed.",
        )
    )

    builds = series.of("build")
    if not builds:
        checks.append(Check("SB-P1", "Versions served", "unknown", "No selene_build_info series."))
    else:
        labels = builds[0].labels
        versions = {
            key: labels.get(key, "?")
            for key in ("service_version", "contract_version", "engine_version", "environment")
        }
        checks.append(
            Check(
                "SB-P1",
                "Versions served",
                "info",
                f"service {versions['service_version']}, contract {versions['contract_version']},"
                f" engine {versions['engine_version']}",
                versions,
            )
        )
    digests = {
        s.labels.get("container", "?"): _digest(s.labels.get("image_id", ""))
        for s in series.of("images")
    }
    distinct = {d for d in digests.values() if d}
    if not distinct:
        checks.append(Check("SB-P2", "Running digest", "unknown", "No running container seen."))
    else:
        checks.append(
            Check(
                "SB-P2",
                "Running digest",
                "pass" if len(distinct) == 1 else "warn",
                f"Service and probe run {next(iter(distinct))[:19]}…"
                if len(distinct) == 1
                else "The service and the probe run different digests.",
                {"digests": digests},
            )
        )
    return checks


def _pipeline(series: _Series) -> dict[str, Any]:
    return {
        "busy": series.one("busy"),
        "submissions_24h": series.by("submissions_24h", "outcome"),
        "jobs_24h": series.by("jobs_24h", "state"),
        "duration_p95_24h": series.one("duration_p95_24h"),
        "probe_runs_24h": series.by("probe_runs_24h", "outcome"),
        "probe_last_success": series.one("probe_last_success"),
    }


def _promotion(envs: Sequence[Environment], per_env: Mapping[str, Mapping[str, Any]]) -> Check:
    digests = {
        env.name: (per_env[env.key]["digests"].get("selene-api") or "")
        for env in envs
        if per_env[env.key]["digests"].get("selene-api")
    }
    if len(digests) < 2:
        return Check("SB-R1", "Promotion", "info", "One environment or fewer runs a digest.")
    same = len(set(digests.values())) == 1
    return Check(
        "SB-R1",
        "Promotion",
        "info",
        "Every environment runs the same digest."
        if same
        else "Environments run different digests: a promotion is pending or held.",
        {"digests": digests},
    )


def audit(
    results: Mapping[str, Sequence[Sample]],
    environments: Sequence[Environment],
    *,
    now: float,
    failed_queries: Iterable[str] = (),
) -> dict[str, Any]:
    """Return the audit of ``environments`` from the results of :data:`QUERIES`.

    A check whose query is missing from ``results`` or named in ``failed_queries`` is
    ``unknown``: a source that could not be read never gives a ``pass``.
    """
    failed_queries = tuple(failed_queries)
    per_env: dict[str, dict[str, Any]] = {}
    for env in environments:
        series = _Series(results, env, failed_queries)
        checks = _environment_checks(series, now)
        digests: Mapping[str, str] = next(
            (c.facts.get("digests", {}) for c in checks if c.id == "SB-P2"), {}
        )
        per_env[env.key] = {
            "name": env.name,
            "cluster": env.cluster,
            "namespace": env.namespace,
            "status": worst(c.status for c in checks),
            "checks": [c.as_dict() for c in checks],
            "pipeline": _pipeline(series),
            "digests": dict(digests),
        }
    promotion = _promotion(environments, per_env)
    return {
        "environments": [per_env[env.key] for env in environments],
        "cross": [promotion.as_dict()],
        "failed_queries": sorted(failed_queries),
        "status": worst(env["status"] for env in per_env.values()),
    }
