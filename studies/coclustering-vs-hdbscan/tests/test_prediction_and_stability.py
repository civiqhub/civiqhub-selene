# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from selene_compare.generators import draw
from selene_compare.methods import fit_block_model
from selene_compare.prediction import hold_out_cells, partition_log_probability
from selene_compare.stability import subsample, subsample_stability


def test_held_out_cells_are_shown_cells() -> None:
    votes = draw("planted_sparse", 80, 20, 0).votes
    mask = hold_out_cells(votes, 0.1, seed=1)
    assert mask.shape == votes.levels.shape
    assert not (mask & ~np.asarray(votes.shown)).any()
    assert mask.sum() == round(0.1 * np.asarray(votes.shown).sum())


def test_true_groups_predict_better_than_no_groups() -> None:
    collective = draw("planted", 150, 30, 0)
    mask = hold_out_cells(collective.votes, 0.1, seed=0)
    train = collective.votes.hold_out(mask)
    assert collective.truth is not None
    grouped = partition_log_probability(train, collective.truth, mask).mean()
    baseline = partition_log_probability(train, -np.ones(150, dtype=np.int64), mask).mean()
    assert grouped > baseline + 0.1


def test_probabilities_are_proper() -> None:
    votes = draw("null", 50, 10, 0).votes
    mask = hold_out_cells(votes, 0.2, seed=0)
    logs = partition_log_probability(votes.hold_out(mask), np.zeros(50, dtype=np.int64), mask)
    assert np.all(logs < 0.0)
    assert np.all(np.isfinite(logs))


def test_subsample_keeps_the_rows() -> None:
    votes = draw("planted", 30, 8, 0).votes
    rows = np.array([3, 5, 7])
    np.testing.assert_array_equal(
        np.asarray(subsample(votes, rows).levels), np.asarray(votes.levels)[rows]
    )


def test_a_constant_method_is_perfectly_stable() -> None:
    votes = draw("planted", 40, 8, 0).votes
    score = subsample_stability(
        votes, lambda sub: np.zeros(sub.levels.shape[0], dtype=np.int64), pairs=2
    )
    assert score == pytest.approx(1.0)


def test_the_block_model_finds_the_planted_shape() -> None:
    collective = draw("planted", 150, 30, 0)
    fit = fit_block_model(collective.votes, 0, groups=(1, 2, 3, 4), blocks=(1, 2, 3))
    assert (fit.n_groups, fit.n_blocks) == (3, 2)


def test_the_block_model_finds_one_group_in_the_null() -> None:
    fit = fit_block_model(draw("null", 150, 30, 0).votes, 0, groups=(1, 2, 3), blocks=(1, 2))
    assert fit.n_groups == 1
