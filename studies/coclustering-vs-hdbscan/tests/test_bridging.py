# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civiqhub_selene.blocks import VoteMatrix
from selene_compare import bridging


def _random_approvals(seed: int = 0, n_voters: int = 40, n_items: int = 9):
    rng = np.random.default_rng(seed)
    approve = rng.random((n_voters, n_items)) < rng.uniform(0.2, 0.8, size=n_items)
    approve[0] = True
    approve[1] = False
    return approve, np.ones_like(approve)


def test_approvals_read_the_two_highest_of_five_levels():
    votes = VoteMatrix.from_arrays(
        np.array([[1, 3, 4, 5, 0], [5, 4, 3, 0, 2]]),
        shown=np.array([[True, True, True, True, True], [True, True, True, False, True]]),
    )
    approve, voted = bridging.approvals(votes)
    assert approve.astype(int).tolist() == [[0, 0, 1, 1, 0], [1, 1, 0, 0, 0]]
    assert voted.astype(int).tolist() == [[1, 1, 1, 1, 0], [1, 1, 1, 0, 1]]


def test_pairwise_disagreement_is_the_hamming_disagreement_of_the_approvers():
    # Theorem 6 of Blair et al. (2026), up to their normalising constant: the split
    # evaluator counts a separated pair once and multiplies by 4, the sum over ordered
    # pairs counts it twice.
    approve, voted = _random_approvals()
    n_voters, n_items = approve.shape
    scores = bridging.pairwise_disagreement(approve, voted)
    differ = (approve[:, None, :] != approve[None, :, :]).sum(axis=2) / n_items
    for item in range(n_items):
        approvers = np.flatnonzero(approve[:, item])
        expected = 2.0 * differ[np.ix_(approvers, approvers)].sum() / n_voters**2
        assert scores[item] * (n_items - 1) / n_items == pytest.approx(expected)


def test_harmonic_score_is_the_score_over_the_approval_rate():
    approve, voted = _random_approvals(1)
    rate = approve.mean(axis=0)
    assert bridging.harmonic_pairwise_disagreement(approve, voted) == pytest.approx(
        bridging.pairwise_disagreement(approve, voted) / rate
    )


def test_p_mean_at_one_is_the_approval_rate_and_decreases_with_p():
    approve, voted = _random_approvals(2)
    assert bridging.p_mean(approve, voted, p=1.0) == pytest.approx(approve.mean(axis=0))
    smallest = bridging.p_mean(approve, voted)
    middle = bridging.p_mean(approve, voted, p=-1.0)
    geometric = bridging.p_mean(approve, voted, p=0.0)
    assert np.all(smallest <= middle + 1e-12)
    assert np.all(middle <= geometric + 1e-12)
    assert np.all(geometric <= approve.mean(axis=0) + 1e-12)
    with pytest.raises(ValueError, match="at most 1"):
        bridging.p_mean(approve, voted, p=2.0)


def test_a_one_sided_item_scores_below_an_item_both_sides_approve():
    camp = np.repeat([0, 1], 30)
    rng = np.random.default_rng(3)
    divisive = np.column_stack([camp == (j % 2) for j in range(6)])
    one_sided = camp == 0
    shared = rng.random(60) < 0.6
    approve = np.column_stack([divisive, one_sided, shared])
    voted = np.ones_like(approve)
    for score in (bridging.pairwise_disagreement, bridging.p_mean):
        values = score(approve, voted)
        assert values[-1] > 5 * values[-2]


def test_estimators_skip_the_cells_without_a_vote():
    approve, voted = _random_approvals(4, n_voters=400)
    rng = np.random.default_rng(5)
    seen = rng.random(approve.shape) < 0.6
    partial = bridging.pairwise_disagreement(approve & seen, seen)
    complete = bridging.pairwise_disagreement(approve, voted)
    assert np.abs(partial - complete).max() < 0.05
    assert bridging.kendall_tau(partial, complete) > 0.5


def test_group_scores_read_the_approval_rate_of_each_group():
    approve = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 1, 1]], dtype=bool)
    voted = np.ones_like(approve)
    groups = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    raw = bridging.group_approval(approve, voted, groups, smoothing=0.0)
    assert raw.tolist() == [[1.0, 0.5, 0.0], [0.0, 1.0, 1.0]]
    polis = bridging.group_approval(approve, voted, groups)
    assert polis[0].tolist() == pytest.approx([3 / 4, 2 / 4, 1 / 4])
    assert bridging.smallest_group_approval(raw).tolist() == [0.0, 0.5, 0.0]
    assert bridging.group_aware_consensus(raw).tolist() == [0.0, 0.5, 0.0]


def test_group_pairwise_disagreement_matches_the_score_of_many_independent_voters():
    rng = np.random.default_rng(6)
    rates = rng.uniform(0.05, 0.95, size=(3, 12))
    shares = np.array([0.5, 0.3, 0.2])
    group = rng.choice(3, size=4000, p=shares)
    approve = rng.random((4000, 12)) < rates[group]
    voted = np.ones_like(approve)
    memberships = np.eye(3)[group]
    observed = bridging.group_approval(approve, voted, memberships, smoothing=0.0)
    from_groups = bridging.group_pairwise_disagreement(observed, memberships.mean(axis=0))
    direct = bridging.pairwise_disagreement(approve, voted)
    assert from_groups == pytest.approx(direct, abs=0.01)


def test_group_disagreement_is_zero_only_for_unanimous_groups():
    rates = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    table = bridging.group_disagreement(rates)
    assert table[0, 0] == 0.0
    assert table[0, 1] == pytest.approx(2 / 3)
    assert table[1, 0] == table[0, 1]


def test_shrunk_rates_pull_a_thin_item_toward_its_block():
    rng = np.random.default_rng(7)
    approve = rng.random((200, 6)) < 0.8
    voted = np.ones_like(approve)
    voted[:, 0] = False
    voted[:3, 0] = True
    approve[:, 0] = False
    groups = np.ones((200, 1))
    blocks = np.ones((6, 1))
    raw = bridging.group_approval(approve, voted, groups, smoothing=0.0)
    shrunk = bridging.shrunk_group_approval(approve, voted, groups, blocks, strength=5.0)
    assert raw[0, 0] == 0.0
    assert 0.3 < shrunk[0, 0] < 0.8
    assert shrunk[0, 1:] == pytest.approx(raw[0, 1:], abs=0.02)


def test_block_weights_give_each_block_the_same_weight():
    weights = bridging.block_split_weights(np.array([0, 0, 0, 0, 1, 2, 2]))
    assert weights.sum() == pytest.approx(1.0)
    assert weights[:4].sum() == pytest.approx(weights[4]) == pytest.approx(weights[5:].sum())
    approve, voted = _random_approvals(8, n_items=7)
    uniform = bridging.pairwise_disagreement(approve, voted, np.ones(7))
    assert uniform == pytest.approx(bridging.pairwise_disagreement(approve, voted))


def test_polis_groups_finds_two_camps_and_leaves_out_thin_voters():
    camp = np.repeat([0, 1], 40)
    rng = np.random.default_rng(9)
    lean = np.where(np.arange(12) % 2 == 0, 0.9, 0.1)
    approve = rng.random((80, 12)) < np.where(camp[:, None] == 0, lean, 1.0 - lean)
    voted = np.ones_like(approve)
    voted[0, 3:] = False
    labels = bridging.polis_groups(approve & voted, voted, seed=0)
    assert labels[0] == -1
    kept = labels >= 0
    assert len(np.unique(labels[kept])) == 2
    agree = np.mean(labels[kept] == camp[kept])
    assert max(agree, 1 - agree) > 0.95


def test_kendall_tau_handles_order_ties_and_missing_scores():
    assert bridging.kendall_tau(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 9.0])) == 1.0
    assert bridging.kendall_tau(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])) == -1.0
    assert np.isnan(bridging.kendall_tau(np.array([1.0, 1.0]), np.array([1.0, 2.0])))
    with_gap = bridging.kendall_tau(np.array([1.0, np.nan, 3.0]), np.array([1.0, 5.0, 2.0]))
    assert with_gap == 1.0
