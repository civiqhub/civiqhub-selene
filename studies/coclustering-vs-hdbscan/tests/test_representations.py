# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civiqhub_selene.blocks import VoteMatrix
from selene_compare.generators import draw
from selene_compare.representations import l1_distances, pca_points, spectral_points


def _brute_force(levels: np.ndarray, shown: np.ndarray, n_levels: int) -> np.ndarray:
    voted = (levels > 0) & shown
    m = levels.shape[0]
    out = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            both = voted[i] & voted[j]
            if i == j:
                continue
            if not both.any():
                out[i, j] = 1.0
            else:
                out[i, j] = np.abs(levels[i, both] - levels[j, both]).mean() / (n_levels - 1)
    return out


def test_l1_matches_the_definition() -> None:
    votes = draw("planted_sparse", 40, 15, 2).votes
    expected = _brute_force(np.asarray(votes.levels), np.asarray(votes.shown), votes.n_levels)
    np.testing.assert_allclose(l1_distances(votes), expected, atol=1e-12)


def test_l1_is_a_symmetric_distance_in_the_unit_interval() -> None:
    distances = l1_distances(draw("planted", 50, 20, 0).votes)
    np.testing.assert_allclose(distances, distances.T)
    assert distances.min() >= 0.0
    assert distances.max() <= 1.0
    assert np.all(np.diag(distances) == 0.0)


def test_voters_without_shared_items_are_at_distance_one() -> None:
    votes = VoteMatrix.from_arrays(np.array([[5, 0], [0, 1]]))
    assert l1_distances(votes)[0, 1] == 1.0


@pytest.mark.parametrize("represent", [pca_points, spectral_points])
def test_points_have_one_row_per_voter(represent) -> None:  # type: ignore[no-untyped-def]
    points = represent(draw("planted", 50, 20, 0).votes, 3)
    assert points.shape == (50, 3)
    assert np.all(np.isfinite(points))
