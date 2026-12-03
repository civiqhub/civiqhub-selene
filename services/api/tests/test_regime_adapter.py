# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The adapter of regime.histogram/1 calls the real engine and maps it faithfully."""

import copy
import json
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest
from jsonschema import Draft202012Validator

import make_fixtures
import selene_contract
from selene_api.adapters import InstanceLimits, adapter_for
from selene_api.adapters.base import canonical_json
from selene_api.adapters.regime_histogram import RegimeHistogramV1
from selene_api.errors import ApiError

Reader = Callable[[str], Any]
Validator = Callable[[str], Draft202012Validator]
ADAPTER = RegimeHistogramV1()
WIDE = InstanceLimits(max_voters=20_000, max_items=5_000, max_cells=2_000_000, max_work=10**13)
# The application refuses an unknown schema version before it reaches any adapter.
INVALID = sorted(
    path.stem
    for path in (make_fixtures.FIXTURES / "regime-histogram-1" / "invalid").glob("*.json")
    if path.stem != "schema-version-3"
)


def raw(submission: dict[str, Any]) -> bytes:
    return json.dumps(submission).encode()


def reference() -> dict[str, Any]:
    return make_fixtures.regime_submission()


def test_the_adapter_serves_regime_histogram_1() -> None:
    assert type(adapter_for("regime.histogram", 1)) is RegimeHistogramV1
    assert adapter_for("regime.histogram", 3) is None


def test_the_transfer_object_defaults_are_those_of_the_contract() -> None:
    from selene_api.schemas import RegimeHistogramV1Parameters

    assert RegimeHistogramV1Parameters().model_dump() == make_fixtures.regime_defaults()


class TestPreparation:
    def test_the_fingerprint_is_the_one_the_contract_defines(self) -> None:
        submission = reference()
        task = ADAPTER.prepare(raw(submission), WIDE)
        assert task.content_fingerprint == make_fixtures.content_fingerprint(submission)
        assert task.payload == make_fixtures.normalised(submission)["payload"]

    def test_the_defaults_are_filled_and_numbers_normalised(self) -> None:
        implicit = reference()
        explicit = copy.deepcopy(implicit)
        explicit["payload"]["parameters"] = make_fixtures.regime_defaults() | {
            "min_votes": 5,
            "kept_samples": 8,
        }
        first = ADAPTER.prepare(raw(implicit), WIDE)
        assert first.content_fingerprint == ADAPTER.prepare(raw(explicit), WIDE).content_fingerprint
        whole = copy.deepcopy(implicit)
        whole["payload"]["parameters"]["certainty"] = 1
        decimal = copy.deepcopy(implicit)
        decimal["payload"]["parameters"]["certainty"] = 1.0
        assert (
            ADAPTER.prepare(raw(whole), WIDE).content_fingerprint
            == ADAPTER.prepare(raw(decimal), WIDE).content_fingerprint
        )

    def test_the_key_and_reference_are_not_content(self) -> None:
        submission = reference()
        other = copy.deepcopy(submission)
        other["submission_key"] = "another-key-0001"
        del other["caller_reference"]
        assert (
            ADAPTER.prepare(raw(other), WIDE).content_fingerprint
            == ADAPTER.prepare(raw(submission), WIDE).content_fingerprint
        )

    @pytest.mark.parametrize(
        "change",
        [
            lambda body: body["payload"]["items"].reverse(),
            lambda body: body["payload"]["items"][0].update(revision="itm-adopt-rev-2"),
            lambda body: body["payload"]["items"][0]["counts"].__setitem__(0, 1),
            lambda body: body["payload"].update(seed=1),
            lambda body: body["payload"]["parameters"].update(draws=401),
        ],
    )
    def test_it_follows_the_content(self, change: Callable[[dict[str, Any]], None]) -> None:
        submission = reference()
        changed = copy.deepcopy(submission)
        change(changed)
        assert (
            ADAPTER.prepare(raw(changed), WIDE).content_fingerprint
            != ADAPTER.prepare(raw(submission), WIDE).content_fingerprint
        )

    @pytest.mark.parametrize("name", INVALID)
    def test_each_refusal_has_its_code(self, read_fixture: Reader, name: str) -> None:
        case = read_fixture(f"regime-histogram-1/invalid/{name}.json")
        with pytest.raises(ApiError) as caught:
            ADAPTER.prepare(raw(case["body"]), WIDE)
        assert (caught.value.status, caught.value.code) == (422, case["expect"]["code"])

    def test_a_refusal_names_the_place_not_the_value(self) -> None:
        submission = reference()
        submission["payload"]["items"][2]["id"] = "itm-adopt"
        submission["payload"]["parameters"].update(draws=4, kept_samples=5)
        with pytest.raises(ApiError) as caught:
            ADAPTER.prepare(raw(submission), WIDE)
        assert caught.value.body()["error"]["fields"] == [
            {"path": "payload.items[2].id", "issue": "repeats an item"},
            {"path": "payload.parameters.kept_samples", "issue": "above draws"},
        ]
        assert "itm-adopt" not in json.dumps(caught.value.body())

    def test_the_items_limit_refuses_before_any_computation(self) -> None:
        limits = InstanceLimits(max_voters=1, max_items=6, max_cells=1, max_work=1)
        with pytest.raises(ApiError) as caught:
            ADAPTER.prepare(raw(reference()), limits)
        assert caught.value.code == "limit_exceeded"
        assert [issue.path for issue in caught.value.fields] == ["payload.items"]


class TestComputation:
    def test_the_adapter_equals_a_local_engine_call(self) -> None:
        submission = reference()
        local = make_fixtures.regime_document(make_fixtures.regime_estimate(submission), submission)
        assert ADAPTER.compute(ADAPTER.prepare(raw(submission), WIDE).payload) == local

    def test_the_result_follows_the_contract(self, schema_validator: Validator) -> None:
        result = ADAPTER.compute(ADAPTER.prepare(raw(reference()), WIDE).payload)
        schema_validator("RegimeHistogramV1Result").validate(result)
        selene_contract.check_result(result)

    def test_the_result_matches_the_stored_reference(self, read_fixture: Reader) -> None:
        task = ADAPTER.prepare(raw(reference()), WIDE)
        job = {
            "content_fingerprint": task.content_fingerprint,
            "state": "succeeded",
            "result": ADAPTER.compute(task.payload),
        }
        expected = read_fixture("regime-histogram-1/reference.expected.json")
        assert selene_contract.compare_with_reference(job, expected) == []

    def test_the_items_keep_their_order_and_their_draws(self) -> None:
        submission = reference()
        items = ADAPTER.compute(ADAPTER.prepare(raw(submission), WIDE).payload)["value"]["items"]
        reordered = copy.deepcopy(submission)
        reordered["payload"]["items"].reverse()
        del reordered["payload"]["items"][0]
        others = ADAPTER.compute(ADAPTER.prepare(raw(reordered), WIDE).payload)["value"]["items"]
        assert [item["id"] for item in others] == [item["id"] for item in items[-2::-1]]
        assert others == items[-2::-1]

    def test_an_item_without_a_vote_waits_without_a_place(self) -> None:
        items = ADAPTER.compute(ADAPTER.prepare(raw(reference()), WIDE).payload)["value"]["items"]
        empty = next(item for item in items if item["votes"] == 0)
        assert empty["weights"] is None
        assert empty["verdict"] is None
        assert (empty["call"], empty["samples"], empty["certainty"]) == ("waiting", [], 0.0)

    def test_no_item_is_an_explained_absence(self, read_fixture: Reader) -> None:
        submission = read_fixture("regime-histogram-1/no-items.submission.json")
        result = ADAPTER.compute(ADAPTER.prepare(raw(submission), WIDE).payload)
        assert (result["available"], result["unavailable"]["reason"]) == (False, "no_votes")
        assert "value" not in result

    def test_the_same_seed_gives_the_same_bytes(self) -> None:
        payload = ADAPTER.prepare(raw(reference()), WIDE).payload
        first = canonical_json(ADAPTER.compute(payload))
        assert first == canonical_json(ADAPTER.compute(copy.deepcopy(payload)))
        other = copy.deepcopy(dict(payload))
        other["seed"] += 1
        assert canonical_json(ADAPTER.compute(other)) != first


def test_the_server_side_never_imports_the_engine() -> None:
    code = (
        "import sys; import selene_api.app; "
        "from selene_api.adapters import InstanceLimits; "
        "from selene_api.adapters.regime_histogram import RegimeHistogramV1; "
        "limits = InstanceLimits(20000, 5000, 2000000, 10**13); "
        "RegimeHistogramV1().prepare(open(sys.argv[1], 'rb').read(), limits); "
        "print('numpy' in sys.modules, 'civiqhub_selene.ordinal' in sys.modules)"
    )
    fixture = make_fixtures.FIXTURES / "regime-histogram-1" / "reference.submission.json"
    answer = subprocess.run(
        [sys.executable, "-c", code, str(fixture)], capture_output=True, text=True, check=True
    )
    assert answer.stdout.strip() == "False False"
