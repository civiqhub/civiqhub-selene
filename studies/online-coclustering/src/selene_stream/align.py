# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Names of groups and blocks: matching an estimate to the truth, and reading the errors.

An estimate names its groups and blocks in an arbitrary order. Before any error is read,
the groups and the blocks of the estimate are matched to those of the truth by the pair of
permutations ``(sigma, tau)`` that minimises a distance between the two models: the mean
total variation between the laws of the states of matched co-clusters, plus the mean total
variation between the memberships of matched propositions. Both terms lie in [0, 1]. The
search is exhaustive over the blocks and over the groups, ``Q! L!`` pairs, which stays
small for the shapes of the study (``Q, L <= 6``).

A change of the matching between two instants is a label switch: the study counts them.
"""

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from civiqhub_selene.blocks._arrays import FloatArray, IntArray
from selene_stream.world import Tables

__all__ = ["Errors", "Matching", "errors", "match"]


@dataclass(frozen=True)
class Matching:
    """The pair of permutations that names an estimate after the truth.

    ``groups[q]`` is the group of the estimate matched with the true group ``q``;
    ``blocks[l]`` the block of the estimate matched with the true block ``l``.
    """

    groups: tuple[int, ...]
    blocks: tuple[int, ...]
    distance: float


@dataclass(frozen=True)
class Errors:
    """Errors of an estimate against the truth, after matching.

    Attributes:
        tables: Mean total variation between the laws of the states of matched
            co-clusters, in [0, 1].
        latent_mean: Mean absolute error of the latent means, in levels.
        vote_rate: Mean absolute error of the vote rates.
        items: Mean total variation between the memberships of matched propositions.
        members: Mean total variation between the memberships of the members and their
            true memberships at that instant.
        roles: Share of the (member, block) pairs whose most likely role is the true one.
    """

    tables: float
    latent_mean: float
    vote_rate: float
    items: float
    members: float
    roles: float


def _total_variation(a: FloatArray, b: FloatArray) -> FloatArray:
    distance: FloatArray = 0.5 * np.abs(a - b).sum(axis=-1)
    return distance


def match(
    estimate: Tables, item_estimate: FloatArray, truth: Tables, item_truth: FloatArray
) -> Matching:
    """The matching of :mod:`selene_stream.align` (see the module docstring).

    Args:
        estimate: Tables of the estimate, shape (Q, L).
        item_estimate: Shape (P, L): memberships of the propositions in the estimate.
        truth: True tables, of the same shape.
        item_truth: Shape (P, L): true memberships of the same propositions.
    """
    n_groups, n_blocks = truth.shape
    if estimate.shape != truth.shape:
        raise ValueError(f"shapes differ: {estimate.shape} and {truth.shape}")
    laws, true_laws = estimate.state_probabilities(), truth.state_probabilities()
    group_orders = np.array(list(permutations(range(n_groups))), dtype=np.int64)
    best = Matching(tuple(range(n_groups)), tuple(range(n_blocks)), np.inf)
    for block_order in permutations(range(n_blocks)):
        blocks = np.array(block_order, dtype=np.int64)
        item_term = (
            float(_total_variation(item_estimate[:, blocks], item_truth).mean())
            if item_truth.size
            else 0.0
        )
        # (orders, Q, L): distance of each matched co-cluster, for every order of groups.
        table_term = _total_variation(laws[group_orders][:, :, blocks], true_laws).mean(axis=(1, 2))
        position = int(np.argmin(table_term))
        distance = float(table_term[position]) + item_term
        if distance < best.distance:
            best = Matching(tuple(group_orders[position].tolist()), block_order, distance)
    return best


def errors(
    estimate: Tables,
    voter_estimate: FloatArray,
    item_estimate: FloatArray,
    role_by_block: FloatArray,
    truth: Tables,
    voter_truth: FloatArray,
    item_truth: FloatArray,
    role_truth: IntArray,
    matching: Matching | None = None,
) -> tuple[Errors, Matching]:
    """Errors of an estimate after matching it to the truth.

    Args:
        estimate: Tables of the estimate.
        voter_estimate: Shape (M, Q): memberships of the members in the estimate.
        item_estimate: Shape (P, L).
        role_by_block: Shape (M, L, Q): posterior of the roles in the estimate.
        truth: True tables.
        voter_truth: Shape (M, Q): true memberships at that instant.
        item_truth: Shape (P, L).
        role_truth: Shape (M, L): true roles at that instant.
        matching: A matching to use; by default :func:`match` finds it.
    """
    if matching is None:
        matching = match(estimate, item_estimate, truth, item_truth)
    groups = np.array(matching.groups, dtype=np.int64)
    blocks = np.array(matching.blocks, dtype=np.int64)
    laws = estimate.state_probabilities()[groups][:, blocks]
    table_error = float(_total_variation(laws, truth.state_probabilities()).mean())
    mean_error = float(np.abs(estimate.latent_mean[groups][:, blocks] - truth.latent_mean).mean())
    rate_error = float(np.abs(estimate.vote_rate[groups][:, blocks] - truth.vote_rate).mean())
    item_error = (
        float(_total_variation(item_estimate[:, blocks], item_truth).mean())
        if item_truth.size
        else 0.0
    )
    member_error = (
        float(_total_variation(voter_estimate[:, groups], voter_truth).mean())
        if voter_truth.size
        else 0.0
    )
    # Most likely role of each member on each true block, named after the true groups.
    inverse = np.argsort(groups)
    if role_truth.size:
        likely = role_by_block[:, blocks, :].argmax(axis=2)
        role_share = float((inverse[likely] == role_truth).mean())
    else:
        role_share = 1.0
    return (
        Errors(
            tables=table_error,
            latent_mean=mean_error,
            vote_rate=rate_error,
            items=item_error,
            members=member_error,
            roles=role_share,
        ),
        matching,
    )
