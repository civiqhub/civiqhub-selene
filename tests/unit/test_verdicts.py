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
    MIN_LEVELS,
    VERDICTS,
    Histograms,
    LevelCounts,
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


@given(st.lists(st.integers(0, 30), min_size=5, max_size=5).filter(any))
@settings(max_examples=300)
def test_five_levels_place_as_the_agreement_scale(counts: list[int]) -> None:
    assert place(LevelCounts(tuple(counts))) == place(VoteCounts(tuple(counts)))  # type: ignore[arg-type]


@pytest.mark.parametrize("levels", [2, 3, 4, 6, 7, 10])
def test_landmarks_on_any_number_of_levels(levels: int) -> None:
    lowest = [1] + [0] * (levels - 1)
    highest = [0] * (levels - 1) + [1]
    camps = [1] + [0] * (levels - 2) + [1]
    assert place(LevelCounts(tuple(lowest))).as_tuple() == (F(1), F(0), F(0))
    assert place(LevelCounts(tuple(highest))).as_tuple() == (F(0), F(0), F(1))
    assert place(LevelCounts(tuple(camps))).as_tuple() == (F(0), F(1), F(0))
    for level in range(1, levels - 1):
        unanimity = [0] * levels
        unanimity[level] = 3
        polarity = F(2 * level, levels - 1) - 1
        assert place(LevelCounts(tuple(unanimity))).as_tuple() == (
            (1 - polarity) / 2,
            F(0),
            (1 + polarity) / 2,
        )


@given(st.integers(2, 10).flatmap(lambda k: st.lists(st.integers(0, 20), min_size=k, max_size=k)))
@settings(max_examples=300)
def test_a_place_on_any_scale_is_a_point_of_the_triangle(counts: list[int]) -> None:
    if not any(counts):
        return
    placed = place(LevelCounts(tuple(counts))).as_tuple()
    assert sum(placed) == 1
    assert all(0 <= x <= 1 for x in placed)
    mirrored = place(LevelCounts(tuple(counts[::-1]))).as_tuple()
    assert mirrored == placed[::-1]


def test_two_levels_stay_on_the_sides() -> None:
    placed = place(LevelCounts((3, 1)))
    assert placed.adopt == 0
    assert placed.as_tuple() == (F(1, 2), F(1, 2), F(0))


@pytest.mark.parametrize("counts", [[], [4], [1, -1, 2], [1, 1.0, 2], [True, 0, 1], "abc"])
def test_level_counts_refuse_bad_counts(counts: object) -> None:
    with pytest.raises(InvalidInputError):
        LevelCounts(tuple(counts))  # type: ignore[arg-type]


def test_straighten_refuses_too_few_levels() -> None:
    with pytest.raises(InvalidParameterError):
        straighten(VerdictWeights(F(1), F(0), F(0)), MIN_LEVELS - 1)


def test_the_estimator_reads_mixed_scales() -> None:
    data = Histograms(
        [
            VoteCounts((0, 0, 1, 2, 9), "five"),
            LevelCounts((0, 1, 9), "three"),
            LevelCounts((5, 5, 0, 0, 0, 0, 0, 0, 0, 0), "ten"),
        ]
    )
    result = VerdictTriangle(draws=50, kept_samples=5).estimate(data, seed=7)
    calls = {item.name: item.verdict for item in result.value.items}
    assert calls == {"five": "adopt", "three": "adopt", "ten": "reject"}
    assert LevelCounts((0, 1, 9), "three").levels == 3
    assert "3 levels" in repr(LevelCounts((0, 1, 9), "three"))
