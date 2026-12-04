# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The adapter of coclustering.single/1 calls the real engine and maps it faithfully."""

import ast
import copy
import json
import pathlib
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from jsonschema import Draft202012Validator

import make_fixtures
import selene_contract
from selene_api.adapters import InstanceLimits, adapter_for, kinds
from selene_api.adapters.coclustering_single import (
    CoclusteringSingleV1,
    CoclusteringSingleV2,
    work_of,
)
from selene_api.errors import ApiError

Reader = Callable[[str], Any]
Validator = Callable[[str], Draft202012Validator]
ADAPTER = CoclusteringSingleV1()
WIDE = InstanceLimits(max_voters=20_000, max_items=5_000, max_cells=2_000_000, max_work=10**13)
SOURCE = pathlib.Path(ADAPTER.prepare.__code__.co_filename).resolve().parents[1]


def raw(submission: dict[str, Any]) -> bytes:
    return json.dumps(submission).encode()


def reference() -> dict[str, Any]:
    return make_fixtures.reference_submission()


def test_the_transfer_object_defaults_are_those_of_the_contract() -> None:
    from selene_api.schemas import CoclusteringSingleV1Parameters

    assert CoclusteringSingleV1Parameters().model_dump() == make_fixtures.contract_defaults()


def test_the_kinds_are_coclustering_single_1_and_2_and_regime_histogram_1_and_2() -> None:
    assert kinds() == {"coclustering.single": [1, 2], "regime.histogram": [1, 2]}
    assert type(adapter_for("coclustering.single", 1)) is CoclusteringSingleV1
    assert type(adapter_for("coclustering.single", 2)) is CoclusteringSingleV2
    assert adapter_for("coclustering.single", 3) is None
    assert adapter_for("coclustering.mixed", 1) is None


class TestPreparation:
    def test_the_fingerprint_is_the_one_the_contract_defines(self) -> None:
        submission = reference()
        task = ADAPTER.prepare(raw(submission), WIDE)
        assert task.content_fingerprint == make_fixtures.content_fingerprint(submission)

    def test_the_payload_is_normalised(self) -> None:
        submission = reference()
        shuffled = copy.deepcopy(submission)
        shuffled["payload"]["votes"].reverse()
        shuffled["payload"]["exposure"]["shown_without_vote"].reverse()
        first = ADAPTER.prepare(raw(submission), WIDE)
        second = ADAPTER.prepare(raw(shuffled), WIDE)
        assert first.payload == second.payload
        assert first.content_fingerprint == second.content_fingerprint
        assert first.payload["parameters"] == make_fixtures.contract_defaults() | {
            "n_groups": 2,
            "n_blocks": 2,
            "initialization": "spectral",
        }

    def test_an_integer_tolerance_is_the_same_content(self) -> None:
        submission = reference()
        submission["payload"]["parameters"]["tolerance"] = 0
        as_float = copy.deepcopy(submission)
        as_float["payload"]["parameters"]["tolerance"] = 0.0
        assert (
            ADAPTER.prepare(raw(submission), WIDE).content_fingerprint
            == ADAPTER.prepare(raw(as_float), WIDE).content_fingerprint
        )

    def test_the_key_and_reference_are_kept_out_of_the_payload(self) -> None:
        task = ADAPTER.prepare(raw(reference()), WIDE)
        assert task.submission_key == "test-only:reference:0001"
        assert task.caller_reference == "test-only/generation-1"
        assert set(task.worker_input()) == {"kind", "schema_version", "payload"}

    @pytest.mark.parametrize(
        ("name", "code"),
        [
            ("exposure-unknown", "unsupported_exposure"),
            ("duplicate-vote", "invalid_request"),
            ("duplicate-item", "invalid_request"),
            ("vote-row-out-of-range", "invalid_request"),
            ("listed-cell-out-of-range", "invalid_request"),
            ("voted-cell-listed", "invalid_request"),
            ("score-off-scale", "invalid_request"),
            ("score-as-text", "invalid_request"),
            ("engine-scale", "invalid_request"),
            ("voter-looks-like-email", "invalid_request"),
            ("duplicate-voter", "invalid_request"),
            ("unknown-field", "invalid_request"),
            ("missing-seed", "invalid_request"),
        ],
    )
    def test_each_refusal_has_its_code(self, read_fixture: Reader, name: str, code: str) -> None:
        case = read_fixture(f"coclustering-single-1/invalid/{name}.json")
        with pytest.raises(ApiError) as caught:
            ADAPTER.prepare(raw(case["body"]), WIDE)
        assert (caught.value.status, caught.value.code) == (422, code)
        assert "someone@example.org" not in json.dumps(caught.value.body())

    def test_a_refusal_names_the_place_not_the_value(self) -> None:
        submission = reference()
        submission["payload"]["votes"][4][2] = 7
        with pytest.raises(ApiError) as caught:
            ADAPTER.prepare(raw(submission), WIDE)
        assert caught.value.body()["error"]["fields"] == [
            {"path": "payload.votes[4][2]", "issue": "above the maximum"}
        ]

    @pytest.mark.parametrize(
        ("limits", "path"),
        [
            (
                InstanceLimits(max_voters=11, max_items=5_000, max_cells=10**6, max_work=10**13),
                "payload.voters",
            ),
            (
                InstanceLimits(max_voters=20_000, max_items=5, max_cells=10**6, max_work=10**13),
                "payload.items",
            ),
            (
                InstanceLimits(max_voters=20_000, max_items=5_000, max_cells=71, max_work=10**13),
                "payload",
            ),
            (
                InstanceLimits(max_voters=20_000, max_items=5_000, max_cells=10**6, max_work=10),
                "payload.parameters",
            ),
        ],
    )
    def test_the_limits_refuse_before_any_computation(
        self, limits: InstanceLimits, path: str
    ) -> None:
        with pytest.raises(ApiError) as caught:
            ADAPTER.prepare(raw(reference()), limits)
        assert caught.value.code == "limit_exceeded"
        assert [issue.path for issue in caught.value.fields] == [path]

    def test_the_budget_counts_every_factor(self) -> None:
        parameters = {"n_starts": 6, "max_iterations": 200, "n_groups": 2, "n_blocks": 3}
        assert work_of(12, 6, parameters) == 6 * 200 * 72 * 6 * 5


class TestComputation:
    def test_the_adapter_equals_a_local_engine_call(self) -> None:
        submission = reference()
        local = make_fixtures.result_document(make_fixtures.engine_estimate(submission))
        task = ADAPTER.prepare(raw(submission), WIDE)
        assert ADAPTER.compute(task.payload) == local

    def test_the_result_follows_the_contract(self, schema_validator: Validator) -> None:
        task = ADAPTER.prepare(raw(reference()), WIDE)
        schema_validator("CoclusteringSingleV1Result").validate(ADAPTER.compute(task.payload))

    def test_the_result_matches_the_stored_reference(self, read_fixture: Reader) -> None:
        submission = reference()
        task = ADAPTER.prepare(raw(submission), WIDE)
        job = {
            "content_fingerprint": task.content_fingerprint,
            "state": "succeeded",
            "result": ADAPTER.compute(task.payload),
        }
        expected = read_fixture("coclustering-single-1/reference.expected.json")
        assert selene_contract.compare_with_reference(job, expected) == []

    def test_the_order_of_rows_and_columns_is_kept(self) -> None:
        task = ADAPTER.prepare(raw(reference()), WIDE)
        value = ADAPTER.compute(task.payload)["value"]
        assert value["voters"] == task.payload["voters"]
        assert value["items"] == [item["id"] for item in task.payload["items"]]
        assert value["scores"] == [-2, -1, 0, 1, 2]

    def test_no_vote_is_an_explained_absence(self, read_fixture: Reader) -> None:
        submission = read_fixture("coclustering-single-1/no-votes.submission.json")
        result = ADAPTER.compute(ADAPTER.prepare(raw(submission), WIDE).payload)
        assert result["available"] is False
        assert result["unavailable"]["reason"] == "no_votes"
        assert "value" not in result

    def test_too_few_items_for_the_shape_is_an_explained_absence(self) -> None:
        submission = reference()
        submission["payload"]["parameters"]["n_blocks"] = 10
        result = ADAPTER.compute(ADAPTER.prepare(raw(submission), WIDE).payload)
        assert (result["available"], result["unavailable"]["reason"]) == (False, "not_enough_data")

    def test_the_same_seed_gives_the_same_result(self) -> None:
        payload = ADAPTER.prepare(raw(reference()), WIDE).payload
        assert ADAPTER.compute(payload) == ADAPTER.compute(copy.deepcopy(payload))


class TestCellStates:
    """Neutral vote, shown without a vote and not shown stay three different things."""

    def matrix(self, submission: dict[str, Any]) -> Any:
        return ADAPTER.votes_of(ADAPTER.prepare(raw(submission), WIDE).payload)

    def test_a_neutral_vote_is_a_vote_at_the_middle_rank(self) -> None:
        votes = self.matrix(reference())
        row, column = 2, 1  # vtr-03 voted 0 on itm-b
        assert votes.levels[row, column] == 3
        assert votes.shown[row, column]
        assert votes.voted[row, column]

    def test_scores_become_ranks_through_the_engine_scale(self) -> None:
        votes = self.matrix(reference())
        for row, column, score in make_fixtures.reference_submission()["payload"]["votes"]:
            assert votes.levels[row, column] == score + 3

    def test_a_listed_cell_without_a_vote_is_shown_without_a_vote(self) -> None:
        votes = self.matrix(reference())
        row, column = 1, 5  # vtr-02 saw itm-f and did not vote
        assert votes.shown[row, column]
        assert not votes.voted[row, column]

    def test_a_cell_neither_voted_nor_listed_is_not_shown(self) -> None:
        votes = self.matrix(reference())
        row, column = 2, 4  # vtr-03 never saw itm-e
        assert not votes.shown[row, column]
        assert votes.levels[row, column] == 0

    def test_complete_exposure_shows_every_cell(self) -> None:
        submission = reference()
        submission["payload"]["exposure"] = {"mode": "complete"}
        votes = self.matrix(submission)
        assert votes.shown.all()
        assert int(votes.voted.sum()) == len(submission["payload"]["votes"])

    def test_the_absence_of_a_vote_is_never_read_as_exposure(self) -> None:
        submission = reference()
        submission["payload"]["exposure"]["shown_without_vote"] = []
        votes = self.matrix(submission)
        np.testing.assert_array_equal(votes.shown, votes.voted)


def test_the_server_side_never_imports_numpy() -> None:
    code = (
        "import sys; import selene_api.app, selene_api.server; "
        "from selene_api.adapters import InstanceLimits; "
        "from selene_api.adapters.coclustering_single import CoclusteringSingleV1; "
        "limits = InstanceLimits(20000, 5000, 2000000, 10**13); "
        "CoclusteringSingleV1().prepare(open(sys.argv[1], 'rb').read(), limits); "
        "print('numpy' in sys.modules)"
    )
    fixture = make_fixtures.FIXTURES / "coclustering-single-1" / "reference.submission.json"
    answer = subprocess.run(
        [sys.executable, "-c", code, str(fixture)], capture_output=True, text=True, check=True
    )
    assert answer.stdout.strip() == "False"


def test_no_formula_of_the_engine_is_copied_into_the_service() -> None:
    """Only the adapters and the worker import the engine, and never NumPy directly."""
    for path in sorted(SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        relative = path.relative_to(SOURCE).as_posix()
        if any(module.startswith("civiqhub_selene.blocks") for module in modules):
            assert relative in {"adapters/coclustering_single.py"}, relative
        if relative != "worker.py":
            assert "numpy" not in modules, relative


# Payload schema 2: items on their declared scales ---------------------------------------

V2 = CoclusteringSingleV2()


def survey(read_fixture: Reader) -> dict[str, Any]:
    body: dict[str, Any] = read_fixture("coclustering-single-2/reference.submission.json")
    return body


def test_schema_2_lists_the_scales_in_the_order_the_items_use_them(read_fixture: Reader) -> None:
    body = survey(read_fixture)
    task = V2.prepare(json.dumps(body).encode(), WIDE)
    assert task.schema_version == 2
    assert [scale["id"] for scale in task.payload["scales"]] == ["yes-no", "agree-4", "agree-5"]
    assert task.payload["parameters"]["thresholds"] == {"axis": "auto", "mode": "fixed"}
    # Another order of declaration is the same content.
    reordered = json.loads(json.dumps(body))
    reordered["payload"]["scales"].reverse()
    assert V2.prepare(json.dumps(reordered).encode(), WIDE).content_fingerprint == (
        task.content_fingerprint
    )
    assert (
        task.content_fingerprint
        == read_fixture("coclustering-single-2/reference.expected.json")["content_fingerprint"]
    )


@pytest.mark.parametrize(
    ("change", "path"),
    [
        (
            lambda body: body["payload"]["items"][2].update(scale="agree-7"),
            "payload.items[2].scale",
        ),
        (lambda body: body["payload"]["scales"][1].update(id="yes-no"), "payload.scales[1].id"),
        (
            lambda body: body["payload"]["scales"].append({"id": "extra", "scores": [1, 2, 3, 4]}),
            "payload.scales[3].scores",
        ),
        (
            lambda body: body["payload"]["scales"].append({"id": "extra", "scores": [1, 2, 3]}),
            "payload.scales[3]",
        ),
        (lambda body: body["payload"]["votes"].__setitem__(0, [0, 0, 2]), "payload.votes[0][2]"),
        (
            lambda body: body["payload"]["scales"][2].update(scores=[2, 1, 0, -1, -2]),
            "payload.scales[2].scores",
        ),
    ],
)
def test_schema_2_refuses_scales_that_do_not_follow_the_items(
    read_fixture: Reader, change: Callable[[dict[str, Any]], None], path: str
) -> None:
    body = survey(read_fixture)
    change(body)
    with pytest.raises(ApiError) as refusal:
        V2.prepare(json.dumps(body).encode(), WIDE)
    assert refusal.value.code == "invalid_request"
    assert path in [issue.path for issue in refusal.value.fields]


def test_schema_2_counts_the_states_of_the_longest_scale_in_its_budget(
    read_fixture: Reader,
) -> None:
    body = survey(read_fixture)
    parameters = {**V2.prepare(json.dumps(body).encode(), WIDE).payload["parameters"]}
    assert work_of(12, 9, parameters, 5) == work_of(12, 9, parameters)
    assert work_of(12, 9, parameters, 2) < work_of(12, 9, parameters)
    tight = InstanceLimits(max_voters=100, max_items=100, max_cells=10_000, max_work=1)
    with pytest.raises(ApiError) as refusal:
        V2.prepare(json.dumps(body).encode(), tight)
    assert refusal.value.code == "limit_exceeded"


def test_schema_2_computes_the_reference_survey(read_fixture: Reader) -> None:
    body = survey(read_fixture)
    task = V2.prepare(json.dumps(body).encode(), WIDE)
    document = V2.compute(task.payload)
    expected = read_fixture("coclustering-single-2/reference.expected.json")
    assert document["schema"] == "selene.coclustering.single.result/2"
    value = document["value"]
    assert [scale["id"] for scale in value["scales"]] == ["yes-no", "agree-4", "agree-5"]
    assert value["scale_index"] == [0, 1, 2, 0, 1, 2, 0, 1, 2]
    assert [len(table[0][0]) for table in value["coclusters"]["vote_shares_by_scale"]] == [2, 4, 5]
    assert value["coclusters"]["thresholds"] == [[0.5], [0.25, 0.5, 0.75], [0.2, 0.4, 0.6, 0.8]]
    job = {
        "content_fingerprint": task.content_fingerprint,
        "state": "succeeded",
        "result": document,
    }
    assert selene_contract.compare_with_reference(job, expected) == []
    selene_contract.check_result(document)


def test_schema_2_on_the_product_scale_is_the_computation_of_schema_1(
    read_fixture: Reader,
) -> None:
    first = read_fixture("coclustering-single-1/reference.submission.json")
    second = json.loads(json.dumps(first))
    second["schema_version"] = 2
    payload = second["payload"]
    payload["scales"] = [{"id": "product", "scores": payload.pop("scale")["scores"]}]
    for item in payload["items"]:
        item["scale"] = "product"
    one = ADAPTER.compute(ADAPTER.prepare(json.dumps(first).encode(), WIDE).payload)
    two = V2.compute(V2.prepare(json.dumps(second).encode(), WIDE).payload)
    # The same matrix and the same estimator: the same identity of the computation.
    assert two["provenance"]["input_fingerprint"] == one["provenance"]["input_fingerprint"]
    assert two["provenance"]["fingerprint"] == one["provenance"]["fingerprint"]
    assert two["value"]["group_index"] == one["value"]["group_index"]
    assert two["value"]["coclusters"]["vote_shares_by_scale"] == [
        one["value"]["coclusters"]["vote_shares"]
    ]
    assert "thresholds" not in one["value"]["coclusters"]
    assert two["value"]["scales"] == [{"id": "product", "scores": [-2, -1, 0, 1, 2]}]


def test_schema_2_maps_the_threshold_settings_to_the_engine(read_fixture: Reader) -> None:
    body = survey(read_fixture)
    body["payload"]["parameters"]["thresholds"] = {"axis": "unit", "mode": "estimated"}
    task = V2.prepare(json.dumps(body).encode(), WIDE)
    model = V2._model(task.payload["parameters"])
    assert model.response_model.thresholds.axis == "unit"
    assert model.response_model.thresholds.mode == "estimated"
    default = V2._model(
        V2.prepare(json.dumps(survey(read_fixture)).encode(), WIDE).payload["parameters"]
    )
    assert default.response_model.thresholds is None
