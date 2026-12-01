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


def instrumented(env: Environment, *, running: bool = False) -> dict[str, list[Sample]]:
    """Series of the audit of the algorithm of an instrumented service."""
    base = {"cluster": env.cluster, "namespace": env.namespace}

    def s(value: float, **labels: str) -> Sample:
        return Sample({**base, **labels}, value)

    model = "latent_block_model"
    step = "civiqhub_selene.blocks.single.LatentBlockModel._step"
    current = (
        [
            s(3, quantity="n_groups"),
            s(2, quantity="n_blocks"),
            s(1200, quantity="n_voters"),
            s(80, quantity="n_items"),
            s(96000, quantity="n_cells"),
            s(6, quantity="n_starts"),
            s(2, quantity="start"),
            s(17, quantity="iteration"),
            s(NOW - 4, quantity="started_at_seconds"),
        ]
        if running
        else [s(0, quantity="n_groups"), s(0, quantity="started_at_seconds")]
    )
    results: dict[str, list[Sample]] = {
        "running": [s(1 if running else 0)],
        "slots": [s(1)],
        "current_stage": [s(1, stage="iteration")] if running else [],
        "current": current,
        "stage_info": [
            s(1, model=model, stage="iteration", function=step, complexity="O(M·P·S·Q·L)"),
            s(1, model="any", stage="latent_normal_em", function="f", complexity="O(Q·L·G·K)"),
        ],
        "timeout": [s(120)],
        "cpu_limit": [s(150)],
        "threads": [s(1)],
        "memory_limit": [s(1073741824)],
        "peak_rss": [s(200_000_000)],
        "pod_resources": [
            s(1, resource="cpu", kind="request"),
            s(1610612736, resource="memory", kind="limit"),
        ],
        "iterations_rate_5m": [s(12.5, model=model)],
    }
    for window, factor in (("5m", 1), ("1h", 12), ("24h", 288)):
        results[f"flow_submissions_{window}"] = [
            s(2 * factor, outcome="accepted"),
            s(1 * factor, outcome="busy"),
        ]
        results[f"flow_jobs_{window}"] = [
            s(2 * factor - 1, state="succeeded", reason="value"),
            s(1, state="failed", reason="timeout"),
        ]
    for window in ("1h", "24h"):
        results[f"stage_p50_{window}"] = [
            s(0.2, model=model, stage="iteration"),
            s(4.0, model=model, stage="run"),
            s(0.05, model=model, stage="initialization"),
        ]
        results[f"stage_p95_{window}"] = [
            s(0.4, model=model, stage="iteration"),
            s(9.0, model=model, stage="run"),
        ]
        results[f"stage_count_{window}"] = [s(30, model=model, stage="run")]
        results[f"iteration_p50_{window}"] = [
            s(0.01, model=model, shape="3-4x1-2", size="10k-100k")
        ]
        results[f"iteration_p95_{window}"] = [
            s(0.03, model=model, shape="3-4x1-2", size="10k-100k")
        ]
        results[f"iteration_count_{window}"] = [
            s(900, model=model, shape="3-4x1-2", size="10k-100k")
        ]
        results[f"runs_{window}"] = [s(30, model=model, shape="3-4x1-2", size="10k-100k")]
        results[f"per_start_p50_{window}"] = [s(12, model=model)]
        results[f"per_start_p95_{window}"] = [s(40, model=model)]
        results[f"starts_{window}"] = [
            s(170, model=model, converged="true"),
            s(10, model=model, converged="false"),
        ]
        results[f"loop_p50_{window}"] = [s(0.0004, loop="latent_normal_em")]
        results[f"loop_iterations_p95_{window}"] = [s(8, loop="latent_normal_em")]
        results[f"job_p50_{window}"] = [s(4.2, state="succeeded")]
        results[f"job_p95_{window}"] = [s(9.5, state="succeeded")]
    return results
