# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""``regime.histogram``, payload schema 2: items on scales of K ordered levels."""

import copy
import json
from collections.abc import Callable
from typing import Any

import pytest
from jsonschema import Draft202012Validator

import make_fixtures
import selene_contract
from selene_api.adapters import InstanceLimits, adapter_for
from selene_api.adapters.regime_histogram import RegimeHistogramV2
from selene_api.errors import ApiError

Reader = Callable[[str], Any]
Validator = Callable[[str], Draft202012Validator]
ADAPTER = RegimeHistogramV2()
WIDE = InstanceLimits(max_voters=20_000, max_items=5_000, max_cells=2_000_000, max_work=10**13)
INVALID = sorted(
    path.stem for path in (make_fixtures.FIXTURES / "regime-histogram-2" / "invalid").glob("*.json")
)


def raw(submission: dict[str, Any]) -> bytes:
    return json.dumps(submission).encode()


def reference() -> dict[str, Any]:
    return make_fixtures.regime_submission_2()


def test_the_adapter_serves_regime_histogram_2() -> None:
    assert type(adapter_for("regime.histogram", 2)) is RegimeHistogramV2


def test_the_reference_follows_the_contract(schema_validator: Validator) -> None:
    schema_validator("JobSubmission").validate(reference())


@pytest.mark.parametrize("name", INVALID)
def test_each_negative_case_says_whether_the_schema_refuses_it(
    schema_validator: Validator, read_fixture: Reader, name: str
) -> None:
    case = read_fixture(f"regime-histogram-2/invalid/{name}.json")
    assert schema_validator("JobSubmission").is_valid(case["body"]) is case["schema_valid"]
    assert case["expect"]["status"] == 422


@pytest.mark.parametrize("name", INVALID)
def test_each_refusal_has_its_code(read_fixture: Reader, name: str) -> None:
    case = read_fixture(f"regime-histogram-2/invalid/{name}.json")
    with pytest.raises(ApiError) as caught:
        ADAPTER.prepare(raw(case["body"]), WIDE)
    assert (caught.value.status, caught.value.code) == (422, case["expect"]["code"])
    assert "itm-l3-adopt" not in json.dumps(caught.value.body())


def test_the_fingerprint_is_the_one_the_contract_defines() -> None:
    submission = reference()
    task = ADAPTER.prepare(raw(submission), WIDE)
    assert task.content_fingerprint == make_fixtures.content_fingerprint(submission)


def test_the_order_of_the_declared_scales_is_not_content() -> None:
    submission = reference()
    reordered = copy.deepcopy(submission)
    reordered["payload"]["scales"].reverse()
    assert (
        ADAPTER.prepare(raw(reordered), WIDE).content_fingerprint
        == ADAPTER.prepare(raw(submission), WIDE).content_fingerprint
    )


def test_only_the_order_of_the_scores_matters() -> None:
    submission = reference()
    renamed = copy.deepcopy(submission)
    for scale in renamed["payload"]["scales"]:
        scale["scores"] = [10 * score - 3 for score in scale["scores"]]
    first = ADAPTER.compute(ADAPTER.prepare(raw(submission), WIDE).payload)
    second = ADAPTER.compute(ADAPTER.prepare(raw(renamed), WIDE).payload)
    assert first["value"] == second["value"]


def test_the_adapter_equals_a_local_engine_call() -> None:
    submission = reference()
    local = make_fixtures.regime_document(make_fixtures.regime_estimate(submission), submission)
    assert ADAPTER.compute(ADAPTER.prepare(raw(submission), WIDE).payload) == local


def test_the_result_matches_the_stored_reference(
    schema_validator: Validator, read_fixture: Reader
) -> None:
    task = ADAPTER.prepare(raw(reference()), WIDE)
    result = ADAPTER.compute(task.payload)
    schema_validator("RegimeHistogramV1Result").validate(result)
    selene_contract.check_result(result)
    job = {"content_fingerprint": task.content_fingerprint, "state": "succeeded", "result": result}
    expected = read_fixture("regime-histogram-2/reference.expected.json")
    assert selene_contract.compare_with_reference(job, expected) == []
    calls = [item["call"] for item in expected["expected"]["items"]]
    assert calls == [call for *_rest, call in make_fixtures.REGIME_ITEMS_2]


def test_five_levels_give_the_same_verdicts_as_schema_1() -> None:
    first = make_fixtures.regime_submission()
    second = copy.deepcopy(first)
    second["schema_version"] = 2
    second["payload"]["scales"] = [{"id": "likert-5", "scores": [-2, -1, 0, 1, 2]}]
    for item in second["payload"]["items"]:
        item["scale"] = "likert-5"
    one = adapter_for("regime.histogram", 1)
    assert one is not None
    by_one = one.compute(one.prepare(raw(first), WIDE).payload)
    by_two = ADAPTER.compute(ADAPTER.prepare(raw(second), WIDE).payload)
    assert by_two["value"] == by_one["value"]
