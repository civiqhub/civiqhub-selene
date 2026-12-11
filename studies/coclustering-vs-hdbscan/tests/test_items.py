# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from civiqhub_selene.blocks import VoteMatrix
from selene_compare.designs import draw_design
from selene_compare.items import (
    ITEM_SPACES,
    cluster_items,
    fit_mixed,
    group_histogram_points,
    histogram_points,
    item_histograms,
    item_points,
)
from selene_compare.metrics import relabel_noise


def test_histograms_count_the_votes_of_each_item() -> None:
    votes = VoteMatrix.from_arrays(np.array([[1, 5, 0], [1, 4, 0], [2, 0, 0]]))
    histograms = item_histograms(votes)
    assert histograms[0].tolist() == pytest.approx([2 / 3, 1 / 3, 0, 0, 0])
    assert histograms[1].tolist() == pytest.approx([0, 0, 0, 0.5, 0.5])
    assert histograms[2].tolist() == pytest.approx([0.2] * 5)
    weighted = item_histograms(votes, np.array([1.0, 0.0, 1.0]))
    assert weighted[0].tolist() == pytest.approx([0.5, 0.5, 0, 0, 0])


def test_the_distance_of_histogram_points_is_the_hellinger_distance() -> None:
    votes = VoteMatrix.from_arrays(np.array([[1, 5], [1, 4], [2, 5], [3, 3]]))
    first, second = item_histograms(votes)
    hellinger = np.sqrt(0.5 * np.sum((np.sqrt(first) - np.sqrt(second)) ** 2))
    points = histogram_points(votes)
    assert np.linalg.norm(points[0] - points[1]) == pytest.approx(np.sqrt(2.0) * hellinger)


@pytest.mark.parametrize("space", ITEM_SPACES)
def test_each_space_gives_one_point_per_item(space: str) -> None:
    design = draw_design("regimes", 90, 18, seed=0)
    points = item_points(design.votes, space)
    assert points.shape[0] == 18
    assert np.isfinite(points).all()


def test_an_unknown_space_is_refused() -> None:
    design = draw_design("regimes", 30, 6, seed=0)
    with pytest.raises(ValueError, match="unknown space"):
        item_points(design.votes, "umap")


def test_histograms_find_blocks_with_different_regimes() -> None:
    design = draw_design("regimes", 300, 60, seed=0)
    found = cluster_items(histogram_points(design.votes), 5)
    assert found.n_clusters == 3
    assert adjusted_rand_score(design.item_truth, found.labels) == 1.0


def test_histograms_merge_mirror_blocks_and_group_histograms_do_not() -> None:
    design = draw_design("mirror", 300, 60, seed=0)
    truth = design.item_truth
    assert truth is not None
    mirror = np.isin(truth, [design.block_names.index(name) for name in ("cleave_a", "cleave_b")])
    blind = cluster_items(histogram_points(design.votes), 5).labels[mirror]
    assert len(np.unique(blind[blind >= 0])) == 1
    by_group = group_histogram_points(design.votes, design.voter_memberships)
    assert by_group.shape == (60, 15)
    seeing = relabel_noise(cluster_items(by_group, 5).labels, "noise_as_singletons")
    assert adjusted_rand_score(truth[mirror], seeing[mirror]) == 1.0


def test_hdbscan_reports_noise_and_strength() -> None:
    rng = np.random.default_rng(0)
    points = np.vstack([rng.normal(0, 0.05, (20, 2)), rng.normal(3, 0.05, (20, 2)), [[10, 10]]])
    found = cluster_items(points, 5)
    assert found.n_clusters == 2
    assert found.labels[-1] == -1
    assert found.noise_share == pytest.approx(1 / 41)
    assert found.strength[-1] == 0.0


def test_the_mixed_membership_model_finds_the_items_between_two_blocks() -> None:
    design = draw_design("regimes", 150, 30, seed=0, mixed_items=0.2)
    value = fit_mixed(design.votes, 3, 3, seed=0)
    phi = np.asarray(value.block_memberships)
    theta = np.asarray(value.group_memberships)
    assert phi.shape == (30, 3)
    assert theta.shape == (150, 3)
    assert phi.sum(axis=1) == pytest.approx(1.0)
    assert design.item_memberships is not None
    mixed = design.item_memberships.max(axis=1) < 0.99
    mixedness = 1.0 - phi.max(axis=1)
    assert mixedness[mixed].mean() > mixedness[~mixed].mean() + 0.2
