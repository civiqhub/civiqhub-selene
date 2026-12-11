# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from selene_compare.designs import (
    BLOCKS,
    DESIGNS,
    draw_design,
    draw_gradient,
    draw_ideal_points,
    thin_by_voter,
)


@pytest.mark.parametrize("name", list(DESIGNS))
def test_a_design_has_the_asked_shape_and_a_truth_on_both_sides(name: str) -> None:
    design = draw_design(name, 60, 20, seed=2)
    levels = np.asarray(design.votes.levels)
    assert levels.shape == (60, 20)
    assert levels.min() >= 0
    assert levels.max() <= 5
    assert design.voter_truth.shape == (60,)
    assert design.item_truth is not None
    assert len(np.unique(design.item_truth)) == len(DESIGNS[name])
    assert design.approval.shape == (design.voter_memberships.shape[1], 20)
    assert all(block in BLOCKS for block in design.block_names)


@pytest.mark.parametrize("name", list(DESIGNS))
def test_a_design_is_reproducible_from_its_seed(name: str) -> None:
    first = draw_design(name, 40, 10, 5).votes.fingerprint()
    assert first == draw_design(name, 40, 10, 5).votes.fingerprint()
    assert first != draw_design(name, 40, 10, 6).votes.fingerprint()


def test_mirror_blocks_share_their_histogram_but_not_their_approvers() -> None:
    design = draw_design("mirror", 3000, 20, seed=0, vote_rate=1.0)
    truth = design.item_truth
    assert truth is not None
    levels = np.asarray(design.votes.levels)
    first = levels[:, truth == design.block_names.index("cleave_a")]
    second = levels[:, truth == design.block_names.index("cleave_b")]
    histogram_first = np.bincount(first.ravel(), minlength=6)[1:] / first.size
    histogram_second = np.bincount(second.ravel(), minlength=6)[1:] / second.size
    assert histogram_first == pytest.approx(histogram_second, abs=0.02)
    camp_a = design.voter_truth == 0
    assert first[camp_a].mean() > 4.0
    assert second[camp_a].mean() < 2.0


def test_approval_is_the_probability_of_the_two_highest_levels() -> None:
    design = draw_design("regimes", 3000, 12, seed=1, vote_rate=1.0)
    levels = np.asarray(design.votes.levels)
    for group in range(3):
        observed = (levels[design.voter_truth == group] >= 4).mean(axis=0)
        assert observed == pytest.approx(design.approval[group], abs=0.05)


def test_shares_and_mixed_memberships_follow_the_options() -> None:
    design = draw_design(
        "polarised",
        200,
        40,
        seed=3,
        group_shares=(0.5, 0.3, 0.2),
        block_shares=(4, 1, 1, 1, 1),
        mixed_voters=0.25,
        mixed_items=0.2,
    )
    assert np.bincount(design.voter_truth).tolist() == [100, 60, 40]
    assert np.sum(design.voter_memberships.max(axis=1) < 0.99) == 50
    assert design.item_memberships is not None
    assert np.sum(design.item_memberships.max(axis=1) < 0.99) == 8
    assert design.item_memberships.sum(axis=0).round().tolist() == pytest.approx(
        [20, 5, 5, 5, 5], abs=3
    )
    plain = draw_design("polarised", 200, 40, seed=3, block_shares=(4, 1, 1, 1, 1))
    assert plain.item_truth is not None
    assert np.bincount(plain.item_truth).tolist() == [20, 5, 5, 5, 5]
    assert design.voter_memberships.sum(axis=1) == pytest.approx(1.0)


def test_the_gradient_has_no_blocks_and_tilts_from_one_camp_to_the_other() -> None:
    design = draw_gradient(90, 15, seed=0)
    assert design.item_truth is None
    assert np.all(np.diff(design.approval[0]) > 0)
    assert np.all(np.diff(design.approval[1]) < 0)
    assert np.asarray(design.votes.levels).shape == (90, 15)


def test_ideal_points_draw_camps_or_a_cloud() -> None:
    votes, positions, slopes, intercepts = draw_ideal_points(200, 30, seed=0, camp_share=0.65)
    assert np.asarray(votes.levels).shape == (200, 30)
    assert np.asarray(votes.levels).min() >= 1
    assert slopes.shape == intercepts.shape == (30,)
    assert np.sum(positions < 0) == 130
    assert np.sum(np.abs(positions) < 0.3) < 10
    _, cloud, _, _ = draw_ideal_points(200, 30, seed=0, camps=False)
    assert np.sum(np.abs(cloud) < 0.3) > 20
    partial, _, _, _ = draw_ideal_points(200, 30, seed=0, vote_rate=0.4)
    shown = np.asarray(partial.shown)
    assert 0.3 < shown.mean() < 0.5
    assert np.all(np.asarray(partial.levels)[~shown] == 0)


def test_thinning_hides_cells_without_turning_them_into_abstentions() -> None:
    design = draw_design("mirror", 200, 40, seed=0, vote_rate=1.0)
    thinned, kept = thin_by_voter(design.votes, seed=0)
    shown = np.asarray(thinned.shown)
    levels = np.asarray(thinned.levels)
    assert np.all(levels[~shown] == 0)
    assert np.all(levels[shown] > 0)
    assert np.corrcoef(shown.mean(axis=1), kept)[0, 1] > 0.9
    assert kept.min() >= 0.15
