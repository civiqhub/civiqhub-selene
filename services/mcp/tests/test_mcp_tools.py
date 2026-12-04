# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The tools return the numbers of the engine, unchanged, and explain them consistently."""

from collections.abc import Callable
from typing import Any

import pytest

from civiqhub_selene.ordinal.verdicts import VerdictRule, VerdictTriangle
from selene_mcp import tools
from selene_mcp.datasets import Dataset, load_datasets

EXAMPLE = "synthetic-city-budget"
EXAMPLE_FINGERPRINT = "1cbd8f5c7e83fefc"


@pytest.fixture(scope="module")
def datasets() -> dict[str, Dataset]:
    return load_datasets(None)


def test_the_bundled_example_keeps_its_reference_fingerprint(datasets: dict[str, Dataset]) -> None:
    assert datasets[EXAMPLE].fingerprint() == EXAMPLE_FINGERPRINT


def test_get_verdicts_equals_the_engine_called_directly(datasets: dict[str, Dataset]) -> None:
    answer = tools.get_verdicts(
        datasets,
        EXAMPLE,
        debate_threshold=0.35,
        neutral_band=0.1,
        certainty_threshold=0.7,
        random_seed=7,
    )
    estimator = VerdictTriangle(
        rule=VerdictRule(debate_threshold=0.35, neutral_band=0.1), certainty=0.7
    )
    engine = estimator.estimate(datasets[EXAMPLE].histograms(), seed=7).value
    assert [item["id"] for item in answer["items"]] == [entry.name for entry in engine.items]
    for item, entry in zip(answer["items"], engine.items, strict=True):
        assert item["call"] == entry.call
        assert item["verdict"] == entry.verdict
        assert item["certainty"] == round(entry.certainty, 4)
        assert entry.weights is not None
        assert item["position"]["debate"] == round(float(entry.weights.debate), 4)
    assert answer["counts"] == engine.counts()
    assert answer["settings"] == {
        "debate_threshold": 0.35,
        "neutral_band": 0.1,
        "min_votes": 0,
        "certainty_threshold": 0.7,
        "posterior_draws": 400,
        "random_seed": 7,
    }
    assert answer["engine"]["method"] == "verdict_triangle"
    assert answer["dataset"]["fingerprint"] == EXAMPLE_FINGERPRINT


def test_defaults_are_the_engine_defaults(datasets: dict[str, Dataset]) -> None:
    settings = tools.get_verdicts(datasets, EXAMPLE)["settings"]
    engine = VerdictTriangle()
    assert settings["debate_threshold"] == engine.rule.debate_threshold
    assert settings["neutral_band"] == engine.rule.neutral_band
    assert settings["certainty_threshold"] == engine.certainty
    assert settings["posterior_draws"] == engine.draws


def test_filters_keep_the_counts_of_every_call(datasets: dict[str, Dataset]) -> None:
    whole = tools.get_verdicts(datasets, EXAMPLE)
    adopted = tools.get_verdicts(datasets, EXAMPLE, calls=["adopt"], limit=1)
    assert adopted["counts"] == whole["counts"]
    assert adopted["matched"] == whole["counts"]["adopt"]
    assert len(adopted["items"]) == 1
    assert {item["call"] for item in adopted["items"]} == {"adopt"}
    sure = tools.get_verdicts(datasets, EXAMPLE, min_certainty=0.99)
    assert all(item["certainty"] >= 0.99 for item in sure["items"])


def test_the_debate_threshold_tipping_point_is_where_the_verdict_changes(
    datasets: dict[str, Dataset],
) -> None:
    for item in datasets[EXAMPLE].items:
        detail = tools.get_item(datasets, EXAMPLE, item.id)["item"]
        tipping = detail["tipping_points"]["debate_threshold"]["value"]
        below = tools.get_item(
            datasets, EXAMPLE, item.id, debate_threshold=max(tipping - 0.001, 0)
        )["item"]
        above = tools.get_item(
            datasets, EXAMPLE, item.id, debate_threshold=min(tipping + 0.001, 1)
        )["item"]
        assert below["verdict"] == "debate"
        if tipping < 0.999:
            assert above["verdict"] != "debate"


def test_get_item_returns_counts_samples_and_scale(datasets: dict[str, Dataset]) -> None:
    answer = tools.get_item(datasets, EXAMPLE, "p03", samples=5)
    assert answer["scale"][0] == "Strongly disagree"
    assert answer["item"]["counts"] == [22, 9, 6, 10, 28]
    assert len(answer["item"]["samples"]) == 5


def test_place_histograms_accepts_any_number_of_levels() -> None:
    answer = tools.place_histograms(
        [
            {"id": "a", "counts": [0, 0, 10]},
            {"id": "b", "label": "B", "counts": [5, 0, 0, 0, 0, 0, 5]},
        ]
    )
    calls = {item["id"]: item["verdict"] for item in answer["items"]}
    assert calls == {"a": "adopt", "b": "debate"}


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda d: tools.get_verdicts(d, "nope"), "unknown dataset"),
        (lambda d: tools.get_verdicts(d, EXAMPLE, debate_threshold=1.5), "debate_threshold"),
        (lambda d: tools.get_verdicts(d, EXAMPLE, posterior_draws=10**6), "posterior_draws"),
        (lambda d: tools.get_verdicts(d, EXAMPLE, calls=["maybe"]), "unknown calls"),
        (lambda d: tools.get_item(d, EXAMPLE, "nope"), "unknown item"),
        (lambda d: tools.place_histograms([]), "items"),
        (lambda d: tools.place_histograms([{"id": "a", "counts": [1]}]), "counts"),
        (lambda d: tools.get_verdicts(d, EXAMPLE, tau=0.5), r"tau \(use debate_threshold\)"),
        (lambda d: tools.compare_settings(d, EXAMPLE, []), "configurations"),
        (lambda d: tools.compare_settings(d, EXAMPLE, [{"delta": 0.2}]), "use neutral_band"),
        (lambda d: tools.compare_settings(d, EXAMPLE, [{}] * 13), "1 to 12"),
        (
            lambda d: tools.compare_settings(d, EXAMPLE, [{"posterior_draws": 5000}] * 8),
            "lower posterior_draws",
        ),
        (lambda d: tools.sweep_setting(d, EXAMPLE, "random_seed"), "setting is one of"),
        (lambda d: tools.sweep_setting(d, EXAMPLE, "neutral_band", [0.1] * 22), "1 to 21"),
    ],
)
def test_refused_calls_say_why(
    datasets: dict[str, Dataset], call: Callable[[dict[str, Dataset]], Any], message: str
) -> None:
    with pytest.raises(tools.ToolError, match=message):
        call(datasets)


def test_a_comparison_counts_each_configuration_as_get_verdicts_does(
    datasets: dict[str, Dataset],
) -> None:
    answer = tools.compare_settings(
        datasets, EXAMPLE, [{}, {"label": "more debate", "debate_threshold": 0.3}]
    )
    first, second = answer["configurations"]
    assert first["label"] == "engine defaults"
    assert first["counts"] == tools.get_verdicts(datasets, EXAMPLE)["counts"]
    assert second["counts"] == tools.get_verdicts(datasets, EXAMPLE, debate_threshold=0.3)["counts"]
    assert second["reads"].startswith("more debate: ")
    assert sum(second["counts"].values()) == answer["items"]
    assert first["changed_from_first"] == []
    for change in second["changed_from_first"]:
        assert change["id"] in first["items_by_call"][change["from"]]
        assert change["id"] in second["items_by_call"][change["to"]]
    moved = {change["id"] for change in second["changed_from_first"]}
    same = {
        item
        for call, ids in first["items_by_call"].items()
        for item in ids
        if item in second["items_by_call"][call]
    }
    assert moved | same == {item.id for item in datasets[EXAMPLE].items}


def test_raising_the_debate_threshold_never_adds_debate(datasets: dict[str, Dataset]) -> None:
    rows = tools.sweep_setting(datasets, EXAMPLE, "debate_threshold", certainty_threshold=0)["rows"]
    debates = [row["counts"]["debate"] for row in rows]
    assert debates == sorted(debates, reverse=True)
    assert [row["value"] for row in rows] == list(tools.SWEEP_GRIDS["debate_threshold"])


def test_a_sweep_row_equals_get_verdicts_with_that_value(datasets: dict[str, Dataset]) -> None:
    answer = tools.sweep_setting(datasets, EXAMPLE, "min_votes", [0, 40], neutral_band=0.2)
    assert answer["other_settings"]["neutral_band"] == 0.2
    for row in answer["rows"]:
        expected = tools.get_verdicts(datasets, EXAMPLE, min_votes=row["value"], neutral_band=0.2)
        assert row["counts"] == expected["counts"]
        assert row["reads"].startswith(f"min_votes = {row['value']}: ")
