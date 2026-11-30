# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Synthetic series of a healthy environment, for the tests only."""

from selene_bench.config import Environment
from selene_bench.prometheus import Sample

NOW = 1_800_000_000.0
DEV = Environment("nonprod-mks", "selene-dev", "dev")
STAGING = Environment("nonprod-mks", "selene-staging", "staging")
DIGEST = "sha256:" + "a" * 64


def healthy(env: Environment, digest: str = DIGEST) -> dict[str, list[Sample]]:
    base = {"cluster": env.cluster, "namespace": env.namespace}

    def s(value: float, **labels: str) -> Sample:
        return Sample({**base, **labels}, value)

    image = f"ghcr.io/civiqhub/civiqhub-selene@{digest}"
    return {
        "api_up": [s(1)],
        "probe_up": [s(1)],
        "ready": [s(1)],
        "token": [s(1)],
        "busy": [s(0)],
        "build": [
            s(
                1,
                service_version="0.4.0",
                contract_version="1",
                engine_version="0.9.0",
                environment="dev",
            )
        ],
        "tls_failures_1h": [s(0)],
        "failed_1h": [],
        "memory_ratio": [s(0.42)],
        "contract_ok": [s(1)],
        "check_passed": [s(1, check="computation"), s(1, check="deletion")],
        "reference_match": [
            s(1, reference="coclustering-single-1"),
            s(1, reference="coclustering-single-2"),
        ],
        "reference_info": [s(1, coclustering_single_1="sha256:" + "b" * 64)],
        "probe_interval": [s(900)],
        "probe_last_completed": [s(NOW - 600)],
        "probe_last_success": [s(NOW - 600)],
        "probe_runs_24h": [s(96, outcome="passed")],
        "submissions_24h": [s(97, outcome="accepted")],
        "jobs_24h": [s(97, state="succeeded")],
        "duration_p95_24h": [s(12.5)],
        "images": [
            s(1, container="selene-api", image_id=image),
            s(1, container="probe", image_id=image),
        ],
        "restarts_24h": [s(0, container="selene-api")],
        "acceptance_failed": [s(0)],
    }


def merge(*parts: dict[str, list[Sample]]) -> dict[str, list[Sample]]:
    out: dict[str, list[Sample]] = {}
    for part in parts:
        for key, samples in part.items():
            out.setdefault(key, []).extend(samples)
    return out
