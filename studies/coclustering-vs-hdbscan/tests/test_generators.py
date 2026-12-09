# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from selene_compare.generators import GENERATORS, draw


@pytest.mark.parametrize("name", list(GENERATORS))
def test_a_draw_has_the_asked_shape_and_levels(name: str) -> None:
    collective = draw(name, 60, 12, seed=3)
    levels = np.asarray(collective.votes.levels)
    assert levels.shape == (60, 12)
    assert levels.min() >= 0
    assert levels.max() <= 5
    if collective.truth is not None:
        assert collective.truth.shape == (60,)
        assert collective.n_true_groups == len(np.unique(collective.truth))


@pytest.mark.parametrize("name", list(GENERATORS))
def test_a_draw_is_reproducible_from_its_seed(name: str) -> None:
    assert draw(name, 40, 10, 7).votes.fingerprint() == draw(name, 40, 10, 7).votes.fingerprint()
    assert draw(name, 40, 10, 7).votes.fingerprint() != draw(name, 40, 10, 8).votes.fingerprint()


def test_identifiers_are_synthetic() -> None:
    votes = draw("planted", 5, 4).votes
    assert votes.voters == ("v1", "v2", "v3", "v4", "v5")
    assert votes.items == ("i1", "i2", "i3", "i4")


def test_sparse_draws_fewer_votes_than_planted() -> None:
    def rate(name: str) -> float:
        levels = np.asarray(draw(name, 200, 30, 0).votes.levels)
        return float((levels > 0).mean())

    assert rate("planted_sparse") < 0.5 * rate("planted")


def test_generators_without_groups_have_no_truth() -> None:
    assert draw("null").truth is None
    assert draw("continuum").truth is None
    assert draw("null").n_true_groups == 1
