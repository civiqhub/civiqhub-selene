# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The audit turns series into verdicts, environment by environment."""

from typing import Any

from benchdata import DEV, DIGEST, NOW, STAGING, healthy, merge
from selene_bench.checks import QUERIES, audit, worst
from selene_bench.prometheus import Sample


def statuses(report: dict[str, Any], index: int = 0) -> dict[str, str]:
    return {c["id"]: c["status"] for c in report["environments"][index]["checks"]}


def test_every_query_is_scoped_to_selene_namespaces() -> None:
    for expression in QUERIES.values():
        assert 'namespace=~"selene-.+"' in expression


def test_worst_ignores_info() -> None:
    assert worst(["pass", "info", "warn"]) == "warn"
    assert worst(["info"]) == "pass"
    assert worst(["unknown", "fail"]) == "fail"


def test_a_healthy_environment_passes() -> None:
    report = audit(healthy(DEV), [DEV], now=NOW)
    found = statuses(report)
    assert found.pop("SB-P1") == "info"
    assert set(found.values()) == {"pass"}, found
    env = report["environments"][0]
    assert env["status"] == "pass"
    assert env["pipeline"]["jobs_24h"] == {"succeeded": 97}
    assert env["digests"] == {"selene-api": DIGEST, "probe": DIGEST}
    assert report["status"] == "pass"


def test_series_of_another_environment_are_not_mixed() -> None:
    report = audit(healthy(STAGING), [DEV], now=NOW)
    assert set(statuses(report).values()) <= {"unknown", "pass"}
    assert statuses(report)["SB-V1"] == "unknown"


def test_a_failed_contract_names_its_checks() -> None:
    results = healthy(DEV)
    results["contract_ok"] = [Sample({"cluster": DEV.cluster, "namespace": DEV.namespace}, 0)]
    results["check_passed"][1] = Sample(
        {"cluster": DEV.cluster, "namespace": DEV.namespace, "check": "deletion"}, 0
    )
    report = audit(results, [DEV], now=NOW)
    c1 = next(c for c in report["environments"][0]["checks"] if c["id"] == "SB-C1")
    assert c1["status"] == "fail"
    assert c1["facts"]["failed_checks"] == ["deletion"]
    assert report["status"] == "fail"


def test_warnings() -> None:
    results = healthy(DEV)
    labels = {"cluster": DEV.cluster, "namespace": DEV.namespace}
    results["memory_ratio"] = [Sample(labels, 0.9)]
    results["probe_last_completed"] = [Sample(labels, NOW - 7200)]
    results["restarts_24h"] = [Sample({**labels, "container": "selene-api"}, 2)]
    results["images"][1] = Sample({**labels, "container": "probe", "image_id": "x@sha256:b"}, 1)
    found = statuses(audit(results, [DEV], now=NOW))
    assert {k: found[k] for k in ("SB-H2", "SB-C3", "SB-H3", "SB-P2")} == dict.fromkeys(
        ("SB-H2", "SB-C3", "SB-H3", "SB-P2"), "warn"
    )


def test_failures_of_the_pipeline() -> None:
    results = healthy(DEV)
    labels = {"cluster": DEV.cluster, "namespace": DEV.namespace}
    results["failed_1h"] = [Sample({**labels, "reason": "timeout"}, 1)]
    results["acceptance_failed"] = [Sample(labels, 1)]
    results["reference_match"][0] = Sample({**labels, "reference": "coclustering-single-1"}, 0)
    found = statuses(audit(results, [DEV], now=NOW))
    assert (found["SB-H1"], found["SB-H4"], found["SB-C2"]) == ("fail", "fail", "fail")


def test_nothing_known_is_unknown() -> None:
    report = audit({}, [DEV], now=NOW, failed_queries=["ready"])
    assert report["status"] == "unknown"
    assert report["failed_queries"] == ["ready"]


def test_an_unread_source_never_passes() -> None:
    # Every query failed: the checks that read an absence of series as good news
    # (no failed computation, no restart) must not pass.
    report = audit({}, [DEV], now=NOW, failed_queries=sorted(QUERIES))
    found = statuses(report)
    assert "pass" not in found.values()
    assert found["SB-H1"] == "unknown"
    assert found["SB-H3"] == "unknown"
    assert report["status"] == "unknown"


def test_one_failed_query_makes_only_its_check_unknown() -> None:
    results = {name: samples for name, samples in healthy(DEV).items() if name != "failed_1h"}
    found = statuses(audit(results, [DEV], now=NOW, failed_queries=["failed_1h"]))
    assert found["SB-H1"] == "unknown"
    assert found["SB-H3"] == "pass"


def test_promotion_compares_the_service_digests() -> None:
    other = "sha256:" + "c" * 64
    same = audit(merge(healthy(DEV), healthy(STAGING)), [DEV, STAGING], now=NOW)
    assert same["cross"][0]["detail"].startswith("Every environment")
    held = audit(merge(healthy(DEV), healthy(STAGING, other)), [DEV, STAGING], now=NOW)
    assert held["cross"][0]["facts"]["digests"] == {"dev": DIGEST, "staging": other}
    assert held["cross"][0]["status"] == "info"
