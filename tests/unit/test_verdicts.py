# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import random
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from civiqhub_selene.errors import InvalidInputError, InvalidParameterError
from civiqhub_selene.ordinal import VoteCounts
from civiqhub_selene.ordinal.verdicts import (
    VERDICTS,
    Histograms,
    VerdictRule,
    VerdictTriangle,
    VerdictWeights,
    leik_dispersion,
    leik_weights,
    mean_position,
    place,
    posterior_weights,
    straighten,
)
from civiqhub_selene.registry import default_registry

F = Fraction


def weights(votes: tuple[int, int, int, int, int]) -> tuple[Fraction, Fraction, Fraction]:
    return place(VoteCounts(votes)).as_tuple()


@pytest.mark.parametrize(
    ("votes", "expected"),
    [
        ((7, 0, 0, 0, 0), (1, 0, 0)),
        ((0, 0, 0, 0, 7), (0, 0, 1)),
        ((3, 0, 0, 0, 3), (0, 1, 0)),
        ((0, 4, 0, 0, 0), (F(3, 4), 0, F(1, 4))),
        ((0, 0, 4, 0, 0), (F(1, 2), 0, F(1, 2))),
        ((0, 0, 0, 4, 0), (F(1, 4), 0, F(3, 4))),
        ((1, 1, 0, 0, 0), (1, 0, 0)),
        ((0, 0, 0, 1, 1), (0, 0, 1)),
        ((1, 1, 1, 1, 1), (F(1, 5), F(3, 5), F(1, 5))),
    ],
)
def test_landmarks_of_the_triangle(
    votes: tuple[int, int, int, int, int], expected: tuple[int | Fraction, ...]
) -> None:
    assert weights(votes) == tuple(F(x) for x in expected)


def test_the_prototype_value_of_one_item() -> None:
    placed = [float(x) for x in weights((0, 2, 3, 3, 7))]
    assert placed == pytest.approx([0.016667, 0.311111, 0.672222], abs=1e-6)


def test_leik_identities() -> None:
    votes = VoteCounts((2, 1, 4, 0, 3))
    raw = leik_weights(votes)
    assert raw.debate == leik_dispersion(votes)
    assert raw.polarity == 2 * mean_position(votes) - 1
    assert sum(raw.as_tuple()) == 1


def test_no_vote_has_no_place() -> None:
    with pytest.raises(InvalidInputError):
        place(VoteCounts((0, 0, 0, 0, 0)))


counts = st.tuples(*[st.integers(min_value=0, max_value=60)] * 5).filter(lambda c: sum(c) > 0)


@settings(max_examples=300, deadline=None)
@given(votes=counts)
def test_a_place_is_a_point_of_the_triangle(votes: tuple[int, int, int, int, int]) -> None:
    placed = weights(votes)
    assert sum(placed) == 1
    assert all(weight >= 0 for weight in placed)


@settings(max_examples=300, deadline=None)
@given(votes=counts)
def test_straightening_keeps_the_side(votes: tuple[int, int, int, int, int]) -> None:
    raw = leik_weights(VoteCounts(votes))
    placed = straighten(raw)
    assert (placed.polarity > 0) == (raw.polarity > 0)
    assert (placed.polarity < 0) == (raw.polarity < 0)
    assert placed.debate <= raw.debate


@settings(max_examples=200, deadline=None)
@given(votes=counts)
def test_mirrored_votes_swap_adopt_and_reject(votes: tuple[int, int, int, int, int]) -> None:
    placed = weights(votes)
    mirrored = weights((votes[4], votes[3], votes[2], votes[1], votes[0]))
    assert mirrored == (placed[2], placed[1], placed[0])


def test_straighten_refuses_weights_that_do_not_sum_to_one() -> None:
    with pytest.raises(InvalidInputError):
        straighten(VerdictWeights(F(1, 2), F(1, 2), F(1, 2)))


def test_the_rule() -> None:
    rule = VerdictRule(debate_threshold=0.4, neutral_band=0.15)
    assert rule.classify(VerdictWeights(0.1, 0.4, 0.5)) == "debate"
    assert rule.classify(VerdictWeights(0.3, 0.3, 0.4)) == "indifferent"
    assert rule.classify(VerdictWeights(0.1, 0.3, 0.6)) == "adopt"
    assert rule.classify(VerdictWeights(0.6, 0.3, 0.1)) == "reject"
    with pytest.raises(InvalidParameterError):
        VerdictRule(debate_threshold=1.5)


def test_posterior_draws_are_reproducible_and_in_the_triangle() -> None:
    votes = VoteCounts((0, 2, 3, 3, 7))
    first = posterior_weights(votes, 50, random.Random("7:a"))
    second = posterior_weights(votes, 50, random.Random("7:a"))
    assert first == second
    for position in first:
        assert sum(position.as_tuple()) == pytest.approx(1)
        assert min(position.as_tuple()) >= -1e-12
    with pytest.raises(InvalidParameterError):
        posterior_weights(votes, 0, random.Random(0))


def test_histograms_refuse_two_items_with_one_name() -> None:
    with pytest.raises(InvalidInputError):
        Histograms([VoteCounts((1, 0, 0, 0, 0), "a"), VoteCounts((0, 1, 0, 0, 0), "a")])


def test_the_fingerprint_does_not_depend_on_the_order() -> None:
    a, b = VoteCounts((1, 0, 0, 0, 0), "a"), VoteCounts((0, 1, 0, 0, 0), "b")
    assert Histograms([a, b]).fingerprint() == Histograms([b, a]).fingerprint()


ITEMS = [
    VoteCounts((40, 5, 2, 1, 2), "against"),
    VoteCounts((1, 1, 2, 6, 40), "for"),
    VoteCounts((20, 2, 1, 2, 20), "split"),
    VoteCounts((0, 1, 1, 1, 0), "few"),
    VoteCounts((0, 0, 0, 0, 0), "none"),
]


def test_the_estimator_calls_each_item() -> None:
    result = VerdictTriangle(draws=200, kept_samples=10).estimate(Histograms(ITEMS), seed=3)
    calls = {item.name: item.call for item in result.value.items}
    assert calls["against"] == "reject"
    assert calls["for"] == "adopt"
    assert calls["split"] == "debate"
    assert calls["none"] == "waiting"
    for item in result.value.items:
        assert len(item.samples) == (10 if item.votes else 0)
        if item.votes:
            assert sum(p for _, p in item.probabilities) == pytest.approx(1)
            assert [v for v, _ in item.probabilities] == list(VERDICTS)
    assert result.provenance.randomness is not None


def test_the_estimator_does_not_depend_on_the_order_of_the_items() -> None:
    estimator = VerdictTriangle(draws=100)
    forward = estimator.estimate(Histograms(ITEMS), seed=5).value.items
    backward = estimator.estimate(Histograms(ITEMS[::-1]), seed=5).value.items
    assert {item.name: item for item in forward} == {item.name: item for item in backward}


def test_few_votes_wait() -> None:
    result = VerdictTriangle(draws=50, min_votes=10).estimate(Histograms(ITEMS), seed=0)
    assert {item.name: item.call for item in result.value.items}["few"] == "waiting"


def test_no_item_is_an_explained_absence() -> None:
    result = VerdictTriangle().estimate(Histograms([]), seed=0)
    assert not result.is_available


@pytest.mark.parametrize(
    "settings_",
    [{"certainty": 2.0}, {"draws": 0}, {"min_votes": -1}, {"kept_samples": 500}, {"rule": 0.4}],
)
def test_bad_settings_are_refused(settings_: dict[str, object]) -> None:
    with pytest.raises(InvalidParameterError):
        VerdictTriangle(**settings_)  # type: ignore[arg-type]


def test_the_registry_declares_the_triangle() -> None:
    assert default_registry()["ordinal.verdict_triangle"].load() is VerdictTriangle
