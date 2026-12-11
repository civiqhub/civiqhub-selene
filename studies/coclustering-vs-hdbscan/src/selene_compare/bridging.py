# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Bridging scores of the items, with and without groups of voters.

An item is bridging when voters who usually disagree approve it. Blair, de Raaij,
Procaccia, Rubin-Toles, Shah, Si and Wang (2026), "The Structure of Bridging", define the
mean split bridging functions: every other item ``y`` splits the voters into those who
approve ``y`` and the rest, a split evaluator scores how the approvers of ``x`` spread over
the two sides, and the score of ``x`` is the mean over the splits. This module implements
their pairwise disagreement, harmonic pairwise disagreement and p-mean functions with their
estimators for partial votes, and the scores that need one partition of the voters: the
group-aware consensus of Polis and the smallest group approval of Remesh.

It then adds what a co-clustering makes possible. These additions are proposals of this
study, not results of the paper: a pairwise disagreement computed from groups, group
approvals shrunk toward their block, and splits weighted by block.

Votes on an ordinal scale are first turned into approvals: a vote at one of the highest
levels approves, any other vote disapproves, and a cell without a vote is unobserved.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from civiqhub_selene.blocks import VoteMatrix

__all__ = [
    "Splits",
    "approvals",
    "block_split_weights",
    "group_approval",
    "group_aware_consensus",
    "group_disagreement",
    "group_pairwise_disagreement",
    "harmonic_pairwise_disagreement",
    "kendall_tau",
    "p_mean",
    "pairwise_disagreement",
    "polis_groups",
    "shrunk_group_approval",
    "smallest_group_approval",
    "splits",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


def approvals(votes: VoteMatrix, threshold: int | None = None) -> tuple[BoolArray, BoolArray]:
    """Turn ordinal votes into approvals.

    Args:
        votes: The vote matrix.
        threshold: The lowest level that approves. Defaults to the level above the middle
            of the scale: 4 of 5, so that a neutral vote disapproves.

    Returns:
        ``approve`` and ``voted``, both of shape (M, P). ``approve`` is only true where
        ``voted`` is.
    """
    levels = np.asarray(votes.levels, dtype=np.int64)
    voted = (levels > 0) & np.asarray(votes.shown, dtype=bool)
    if threshold is None:
        threshold = int(votes.n_levels) // 2 + 2
    return voted & (levels >= threshold), voted


@dataclass(frozen=True, eq=False)
class Splits:
    """What the mean split functions read, estimated from partial votes.

    Attributes:
        weight: Shape (P,): the share of approvers of each item ``y`` among its voters.
        inside: Shape (P, P): ``inside[x, y]`` is the share of approvers of ``x`` among the
            voters who approve ``y`` and voted on ``x``. NaN when there are none.
        outside: Shape (P, P): the same among the voters who disapprove ``y``.
        defined: Shape (P, P): whether both shares exist and ``x`` is not ``y``.
    """

    weight: FloatArray
    inside: FloatArray
    outside: FloatArray
    defined: BoolArray


def splits(approve: BoolArray, voted: BoolArray) -> Splits:
    """The estimators of section 7 of the paper, for every pair of items at once."""
    yes = (approve & voted).astype(np.float64)
    no = (voted & ~approve).astype(np.float64)
    both = yes.T @ yes
    only_y = no.T @ yes
    only_x = yes.T @ no
    neither = no.T @ no
    with np.errstate(invalid="ignore", divide="ignore"):
        inside = both / (both + only_y)
        outside = only_x / (only_x + neither)
        weight = yes.sum(axis=0) / (yes.sum(axis=0) + no.sum(axis=0))
    defined = np.isfinite(inside) & np.isfinite(outside)
    np.fill_diagonal(defined, False)
    return Splits(np.nan_to_num(weight), inside, outside, defined)


def block_split_weights(block_of_item: IntArray) -> FloatArray:
    """Shape (P,): weights that give every block of items the same total weight.

    With them, a mean split function no longer counts a divide once per item that
    expresses it: twenty items on one divide weigh as much as two items on another.
    """
    labels = np.asarray(block_of_item, dtype=np.int64)
    sizes = np.bincount(labels)
    return np.asarray(1.0 / sizes[labels] / np.count_nonzero(sizes), dtype=np.float64)


def _mean_over_splits(
    evaluated: FloatArray, defined: BoolArray, weights: FloatArray | None
) -> FloatArray:
    weight = np.ones(evaluated.shape[1]) if weights is None else np.asarray(weights, dtype=float)
    mass = np.where(defined, weight[None, :], 0.0)
    total = mass.sum(axis=1)
    summed = np.where(defined, evaluated, 0.0) * mass
    return np.asarray(
        np.divide(summed.sum(axis=1), total, out=np.full(total.shape, np.nan), where=total > 0)
    )


def pairwise_disagreement(
    approve: BoolArray, voted: BoolArray, split_weights: FloatArray | None = None
) -> FloatArray:
    """Shape (P,): the pairwise disagreement score of each item.

    The split evaluator is ``4 w (1 - w) a1 a2``: the number of pairs of approvers of ``x``
    that the split by ``y`` separates. The score is its mean over the other items ``y``
    whose two sides both hold voters of ``x``; on complete votes it is the mean Hamming
    disagreement of the pairs of approvers of ``x`` (theorem 6 of the paper), up to the
    factor ``m / (m - 1)`` because ``x`` itself is left out of the mean.

    Args:
        approve: Shape (M, P): approvals.
        voted: Shape (M, P): which cells carry a vote.
        split_weights: Shape (P,): a weight per split, uniform by default. See
            :func:`block_split_weights`.
    """
    s = splits(approve, voted)
    evaluated = 4.0 * (s.weight * (1.0 - s.weight))[None, :] * s.inside * s.outside
    return _mean_over_splits(evaluated, s.defined, split_weights)


def harmonic_pairwise_disagreement(
    approve: BoolArray, voted: BoolArray, split_weights: FloatArray | None = None
) -> FloatArray:
    """Shape (P,): pairwise disagreement over the approval rate, split by split.

    It values the spread of the approvers more and the approval rate less.
    """
    s = splits(approve, voted)
    left = s.inside * s.weight[None, :]
    right = s.outside * (1.0 - s.weight)[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        evaluated = np.where(left + right > 0, 4.0 * left * right / (left + right), 0.0)
    return _mean_over_splits(evaluated, s.defined, split_weights)


def p_mean(
    approve: BoolArray,
    voted: BoolArray,
    p: float = -np.inf,
    split_weights: FloatArray | None = None,
) -> FloatArray:
    """Shape (P,): the p-mean score of each item.

    The split evaluator is the weighted power mean of the two approval rates. With
    ``p = -inf``, the default of the paper, it is the smaller of the two; with ``p = 1`` it
    is the approval rate of the item.
    """
    if p > 1:
        raise ValueError(f"p is at most 1, got {p!r}")
    s = splits(approve, voted)
    inside = np.nan_to_num(s.inside)
    outside = np.nan_to_num(s.outside)
    weight = s.weight[None, :]
    if np.isneginf(p):
        evaluated = np.minimum(inside, outside)
    elif p == 0:
        evaluated = inside**weight * outside ** (1.0 - weight)
    else:
        with np.errstate(divide="ignore"):
            powered = weight * inside**p + (1.0 - weight) * outside**p
            evaluated = np.where(np.isfinite(powered), powered ** (1.0 / p), 0.0)
    return _mean_over_splits(evaluated, s.defined, split_weights)


def group_approval(
    approve: BoolArray, voted: BoolArray, memberships: FloatArray, smoothing: float = 1.0
) -> FloatArray:
    """Shape (Q, P): the approval rate of each item in each group.

    Args:
        approve: Shape (M, P): approvals.
        voted: Shape (M, P): which cells carry a vote.
        memberships: Shape (M, Q): the membership of each voter to each group, hard or
            soft. A voter left out of every group has a row of zeros.
        smoothing: The pseudo-count of approvals and of disapprovals: 1 gives the rate
            ``(A + 1) / (R + 2)`` of Polis, 0 the raw rate.
    """
    memberships = np.asarray(memberships, dtype=np.float64)
    approved = memberships.T @ (approve & voted)
    responded = memberships.T @ voted
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = (approved + smoothing) / (responded + 2.0 * smoothing)
    return np.asarray(np.nan_to_num(rates, nan=0.5), dtype=np.float64)


def shrunk_group_approval(
    approve: BoolArray,
    voted: BoolArray,
    memberships: FloatArray,
    block_memberships: FloatArray,
    strength: float = 5.0,
) -> FloatArray:
    """Shape (Q, P): group approval rates pulled toward the rate of the block of the item.

    The rate of the group ``q`` on the item ``x`` becomes ``(A + strength * r) / (R +
    strength)``, where ``r`` is the approval rate of the group over the block of ``x``
    (the mix of its blocks when the item has several). An item with few votes in a group
    borrows from the items the co-clustering found it votes like.

    Args:
        approve: Shape (M, P): approvals.
        voted: Shape (M, P): which cells carry a vote.
        memberships: Shape (M, Q): the membership of each voter to each group.
        block_memberships: Shape (P, L): the membership of each item to each block.
        strength: The number of votes the block is worth.
    """
    memberships = np.asarray(memberships, dtype=np.float64)
    blocks = np.asarray(block_memberships, dtype=np.float64)
    approved = memberships.T @ (approve & voted)
    responded = memberships.T @ voted
    with np.errstate(invalid="ignore", divide="ignore"):
        block_rate = np.nan_to_num((approved @ blocks) / (responded @ blocks), nan=0.5)
    prior = block_rate @ blocks.T
    return np.asarray((approved + strength * prior) / (responded + strength), dtype=np.float64)


def group_aware_consensus(rates: FloatArray) -> FloatArray:
    """Shape (P,): the product over the groups of the approval rates, as Polis does."""
    return np.asarray(np.prod(rates, axis=0), dtype=np.float64)


def smallest_group_approval(rates: FloatArray) -> FloatArray:
    """Shape (P,): the approval rate in the group that approves least, as Remesh does."""
    return np.asarray(np.min(rates, axis=0), dtype=np.float64)


def group_disagreement(rates: FloatArray) -> FloatArray:
    """Shape (Q, Q): the expected Hamming disagreement between a voter of each two groups.

    The entry ``(q, r)`` is the mean over the items of the probability that a voter of
    ``q`` and a voter of ``r`` do not give the same answer, when each approves an item with
    the rate of its group. The diagonal is the disagreement inside a group.
    """
    rates = np.asarray(rates, dtype=np.float64)
    cross = rates @ (1.0 - rates).T
    return np.asarray((cross + cross.T) / rates.shape[1], dtype=np.float64)


def group_pairwise_disagreement(rates: FloatArray, shares: FloatArray) -> FloatArray:
    """Shape (P,): the pairwise disagreement score computed from groups.

    If the voters of a group answer independently with the approval rates of the group,
    the score of the item ``x`` is ``2 * sum over q, r of u_q u_r D_qr``, where ``u_q`` is
    the share of the voters who are in ``q`` and approve ``x`` and ``D`` the disagreement
    between groups over the other items. The factor 2 puts it on the scale of
    :func:`pairwise_disagreement`, whose split evaluator counts each pair of approvers
    once and is normalised by 4. It needs ``Q * P`` rates in place of ``P * P`` pairs of
    items: this is what a co-clustering brings when the votes are few.

    Args:
        rates: Shape (Q, P): the approval rate of each item in each group.
        shares: Shape (Q,): the share of the voters in each group.
    """
    rates = np.asarray(rates, dtype=np.float64)
    shares = np.asarray(shares, dtype=np.float64)
    n_items = rates.shape[1]
    cross = rates @ (1.0 - rates).T
    total = cross + cross.T
    scores = np.empty(n_items)
    for item in range(n_items):
        own = np.outer(rates[:, item], 1.0 - rates[:, item])
        others = (total - own - own.T) / max(n_items - 1, 1)
        approving = shares * rates[:, item]
        scores[item] = 2.0 * approving @ others @ approving
    return scores


def polis_groups(approve: BoolArray, voted: BoolArray, seed: int = 0) -> IntArray:
    """The groups of the Polis pipeline, as the paper describes it; -1 for a voter left out.

    Voters with fewer than ``min(7, P)`` votes are left out. The votes become +1 and -1,
    a missing cell takes the mean of its item, the voters are projected on two principal
    axes and k-means runs for 2 to 5 groups: the number with the best silhouette is kept.
    """
    n_items = approve.shape[1]
    kept = voted.sum(axis=1) >= min(7, n_items)
    labels = np.full(approve.shape[0], -1, dtype=np.int64)
    if kept.sum() < 6:
        return labels
    signed = np.where(approve, 1.0, -1.0)[kept]
    seen = voted[kept]
    counts = seen.sum(axis=0)
    means = np.where(counts > 0, (signed * seen).sum(axis=0) / np.maximum(counts, 1), 0.0)
    filled = np.where(seen, signed, means)
    points = PCA(min(2, *filled.shape), svd_solver="full").fit_transform(filled - means)
    best_score = -np.inf
    best: IntArray | None = None
    for n_groups in range(2, min(5, int(kept.sum()) - 1) + 1):
        found = KMeans(n_groups, n_init=10, random_state=seed).fit_predict(points)
        if len(np.unique(found)) < 2:
            continue
        score = float(silhouette_score(points, found))
        if score > best_score:
            best_score, best = score, np.asarray(found, dtype=np.int64)
    if best is not None:
        labels[kept] = best
    return labels


def kendall_tau(first: FloatArray, second: FloatArray) -> float:
    """Kendall's tau-b of two score vectors; NaN when one of them is constant.

    Items whose score is NaN in either vector are left out.
    """
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    kept = np.isfinite(first) & np.isfinite(second)
    first, second = first[kept], second[kept]
    upper = np.triu_indices(first.shape[0], k=1)
    sign_first = np.sign(first[:, None] - first[None, :])[upper]
    sign_second = np.sign(second[:, None] - second[None, :])[upper]
    ties_free = float(np.sqrt(np.count_nonzero(sign_first) * np.count_nonzero(sign_second)))
    if ties_free == 0:
        return float("nan")
    return float(np.sum(sign_first * sign_second) / ties_free)
