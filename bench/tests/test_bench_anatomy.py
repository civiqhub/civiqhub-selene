# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The audit of the algorithm: flow, live stage, anatomy, iterations, configuration."""

import json
import re

from benchdata import DEV, NOW, STAGING, healthy, instrumented, merge
from selene_bench.anatomy import ANATOMY_QUERIES, RANGES, anatomy, ranges
from selene_bench.checks import QUERIES
from selene_bench.prometheus import Sample, Series
from selene_bench.snapshot import Auditor


def test_query_names_never_clash_and_every_query_is_closed_to_selene_namespaces() -> None:
    assert not set(ANATOMY_QUERIES) & set(QUERIES)
    for expression in (*ANATOMY_QUERIES.values(), *RANGES.values()):
        for selector in re.findall(r"\{([^}]*)\}", expression):
            assert 'namespace=~"selene-.+"' in selector, expression


def test_every_query_aggregates_by_environment() -> None:
    for expression in (*ANATOMY_QUERIES.values(), *RANGES.values()):
        if "sum by" in expression or "max by" in expression:
            assert "cluster, namespace" in expression, expression


def test_the_flow_counts_waiting_succeeded_and_failed_by_window() -> None:
    report = anatomy(instrumented(DEV), [DEV])[DEV.key]
    assert report["instrumented"] is True
    flow = report["flow"]
    assert flow["slots"] == 1
    assert flow["windows"]["5m"]["waiting"] == 1
    assert flow["windows"]["1h"]["succeeded"] == 23
    assert flow["windows"]["1h"]["failed"] == 1
    assert flow["windows"]["24h"]["failed_by_reason"] == {"timeout": 1}
    assert flow["job_seconds"]["1h"] == {"p50": 4.2, "p95": 9.5}


def test_the_live_view_shows_the_running_stage_and_sizes_only_while_running() -> None:
    idle = anatomy(instrumented(DEV), [DEV])[DEV.key]["live"]
    assert idle == {"running": False, "stage": None, "quantities": {}}
    live = anatomy(instrumented(DEV, running=True), [DEV])[DEV.key]["live"]
    assert live["running"] is True
    assert live["stage"] == "iteration"
    assert live["quantities"]["n_groups"] == 3
    assert live["quantities"]["iteration"] == 17


def test_the_stages_come_in_order_with_their_function_and_cost() -> None:
    stages = anatomy(instrumented(DEV), [DEV])[DEV.key]["stages"]
    assert [row["stage"] for row in stages] == ["run", "initialization", "iteration"]
    iteration = stages[-1]
    assert iteration["p50_1h"] == 0.2
    assert iteration["p95_24h"] == 0.4
    assert iteration["function"] == "civiqhub_selene.blocks.single.LatentBlockModel._step"
    assert iteration["complexity"] == "O(M·P·S·Q·L)"
    assert stages[0]["count_24h"] == 30


def test_iterations_by_configuration_per_start_and_inner_loops() -> None:
    iterations = anatomy(instrumented(DEV), [DEV])[DEV.key]["iterations"]
    (row,) = iterations["by_configuration"]
    assert (row["shape"], row["size"], row["p95_1h"], row["runs_24h"]) == (
        "3-4x1-2",
        "10k-100k",
        0.03,
        30,
    )
    per_start = iterations["per_start"]["latent_block_model"]["1h"]
    assert per_start["converged_share"] == round(170 / 180, 4)
    assert (per_start["iterations_p50"], per_start["iterations_p95"]) == (12, 40)
    assert iterations["inner_loops"]["24h"]["latent_normal_em"]["iterations_p95"] == 8
    assert iterations["per_second_5m"] == {"latent_block_model": 12.5}


def test_the_configuration_of_the_instance_and_its_pod() -> None:
    configuration = anatomy(instrumented(DEV), [DEV])[DEV.key]["configuration"]
    assert configuration["timeout_seconds"] == 120
    assert configuration["threads"] == 1
    assert configuration["pod"] == {"cpu/request": 1, "memory/limit": 1610612736}


def test_an_environment_without_the_progress_pipe_is_not_instrumented() -> None:
    report = anatomy(instrumented(DEV), [DEV, STAGING])
    staging = report[STAGING.key]
    assert staging["instrumented"] is False
    assert staging["stages"] == []
    assert staging["flow"]["windows"]["1h"]["succeeded"] == 0


def test_an_unread_query_is_none_not_zero() -> None:
    results = instrumented(DEV)
    report = anatomy(results, [DEV], failed_queries=["flow_jobs_1h"])[DEV.key]
    assert report["flow"]["windows"]["1h"]["succeeded"] is None
    assert report["flow"]["windows"]["5m"]["succeeded"] == 1


def test_ranges_keep_each_environment_its_series_and_drop_non_finite_points() -> None:
    base = {"cluster": DEV.cluster, "namespace": DEV.namespace}
    other = {"cluster": STAGING.cluster, "namespace": STAGING.namespace}
    graphs = ranges(
        {
            "jobs": [
                Series({**base, "state": "succeeded"}, ((1.0, 2.0), (2.0, float("nan")))),
                Series({**other, "state": "failed"}, ((1.0, 1.0),)),
            ]
        },
        [DEV, STAGING],
    )
    assert graphs[DEV.key]["jobs"] == [{"name": "succeeded", "points": [[1.0, 2.0]]}]
    assert graphs[STAGING.key]["jobs"] == [{"name": "failed", "points": [[1.0, 1.0]]}]


class Client:
    def __init__(self, results: dict[str, list[Sample]], range_error: bool) -> None:
        self.results = results
        self.range_error = range_error

    def query(self, expression: str, *, at: float | None = None) -> list[Sample]:
        name = next(k for k, v in {**QUERIES, **ANATOMY_QUERIES}.items() if v == expression)
        return self.results.get(name, [])

    def query_range(
        self, expression: str, *, start: float, end: float, step: float
    ) -> list[Series]:
        from selene_bench.prometheus import PrometheusError

        if self.range_error:
            raise PrometheusError("Prometheus answered 404")
        base = {"cluster": DEV.cluster, "namespace": DEV.namespace}
        return [Series(base, ((start, 1.0), (end, 2.0)))]


def test_the_snapshot_carries_the_anatomy_and_survives_a_missing_range_route() -> None:
    results = merge(healthy(DEV), instrumented(DEV, running=True))
    report = Auditor(Client(results, range_error=True), [DEV], clock=lambda: NOW).run()
    assert report["prometheus"] == "up"
    assert report["status"] == "pass"
    assert report["graphs"]["available"] is False
    assert set(report["graphs"]["failed"]) == set(RANGES)
    env = report["environments"][0]
    assert env["key"] == DEV.key
    assert env["anatomy"]["live"]["stage"] == "iteration"
    assert all(series == [] for series in env["graphs"].values())
    json.dumps(report, allow_nan=False)
    report = Auditor(Client(results, range_error=False), [DEV], clock=lambda: NOW).run()
    assert report["graphs"]["available"] is True
    assert env["anatomy"]["flow"]["slots"] == 1
    assert report["environments"][0]["graphs"]["busy"][0]["points"][-1] == [NOW, 2.0]
