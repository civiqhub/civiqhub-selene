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
    answer = tools.get_verdicts(datasets, EXAMPLE, tau=0.35, delta=0.1, certainty=0.7, seed=7)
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
        "tau": 0.35,
        "delta": 0.1,
        "min_votes": 0,
        "certainty": 0.7,
        "draws": 400,
        "seed": 7,
    }
    assert answer["engine"]["method"] == "verdict_triangle"
    assert answer["dataset"]["fingerprint"] == EXAMPLE_FINGERPRINT


def test_defaults_are_the_engine_defaults(datasets: dict[str, Dataset]) -> None:
    settings = tools.get_verdicts(datasets, EXAMPLE)["settings"]
    engine = VerdictTriangle()
    assert settings["tau"] == engine.rule.debate_threshold
    assert settings["delta"] == engine.rule.neutral_band
    assert settings["certainty"] == engine.certainty
    assert settings["draws"] == engine.draws


def test_filters_keep_the_counts_of_every_call(datasets: dict[str, Dataset]) -> None:
    whole = tools.get_verdicts(datasets, EXAMPLE)
    adopted = tools.get_verdicts(datasets, EXAMPLE, calls=["adopt"], limit=1)
    assert adopted["counts"] == whole["counts"]
    assert adopted["matched"] == whole["counts"]["adopt"]
    assert len(adopted["items"]) == 1
    assert {item["call"] for item in adopted["items"]} == {"adopt"}
    sure = tools.get_verdicts(datasets, EXAMPLE, min_certainty=0.99)
    assert all(item["certainty"] >= 0.99 for item in sure["items"])


def test_the_tau_tipping_point_is_where_the_verdict_changes(datasets: dict[str, Dataset]) -> None:
    for item in datasets[EXAMPLE].items:
        detail = tools.get_item(datasets, EXAMPLE, item.id)["item"]
        tipping = detail["tipping_points"]["tau"]["value"]
        below = tools.get_item(datasets, EXAMPLE, item.id, tau=max(tipping - 0.001, 0))["item"]
        above = tools.get_item(datasets, EXAMPLE, item.id, tau=min(tipping + 0.001, 1))["item"]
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
        (lambda d: tools.get_verdicts(d, EXAMPLE, tau=1.5), "tau"),
        (lambda d: tools.get_verdicts(d, EXAMPLE, draws=10**6), "draws"),
        (lambda d: tools.get_verdicts(d, EXAMPLE, calls=["maybe"]), "unknown calls"),
        (lambda d: tools.get_item(d, EXAMPLE, "nope"), "unknown item"),
        (lambda d: tools.place_histograms([]), "items"),
        (lambda d: tools.place_histograms([{"id": "a", "counts": [1]}]), "counts"),
    ],
)
def test_refused_calls_say_why(
    datasets: dict[str, Dataset], call: Callable[[dict[str, Dataset]], Any], message: str
) -> None:
    with pytest.raises(tools.ToolError, match=message):
        call(datasets)
