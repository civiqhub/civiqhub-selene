# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The items side: what HDBSCAN reads of an item, and the mixed-membership model.

A block of the co-clustering is a set of items that every group of voters answers alike.
HDBSCAN has no such definition: it clusters the items in a space that has to be chosen.
Four spaces are offered here. They do not hold the same information:

* ``histogram``: the histogram of the votes of the item. It forgets who voted what.
* ``profile``: the votes of the item, voter by voter, on a few principal axes.
* ``spectral``: the item vectors of the spectral embedding of the engine.
* ``group_histogram``: one histogram per group of voters. It needs groups, so it is a
  reading of a co-clustering rather than a method of its own.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

from civiqhub_selene.blocks import (
    FixedStart,
    LatentBlockModel,
    MixedMembershipBlockModel,
    SpectralStart,
    VoteMatrix,
)
from civiqhub_selene.blocks.spectral import spectral_embedding

__all__ = [
    "ITEM_SPACES",
    "ItemClusters",
    "cluster_items",
    "fit_mixed",
    "group_histogram_points",
    "histogram_points",
    "item_histograms",
    "item_points",
    "profile_points",
    "spectral_item_points",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

ITEM_SPACES = ("histogram", "profile", "spectral")
"""The spaces of the items that need no groups of voters."""


def _voted(votes: VoteMatrix) -> tuple[IntArray, NDArray[np.bool_]]:
    levels = np.asarray(votes.levels, dtype=np.int64)
    voted = (levels > 0) & np.asarray(votes.shown, dtype=bool)
    return levels, voted


def item_histograms(votes: VoteMatrix, weights: FloatArray | None = None) -> FloatArray:
    """Shape (P, K): the share of each level among the votes of each item.

    Args:
        votes: The vote matrix.
        weights: One weight per voter, for the histogram of a group with soft memberships.
            Defaults to 1 for everyone.

    An item with no vote has the uniform histogram.
    """
    levels, voted = _voted(votes)
    n_levels = int(votes.n_levels)
    weight = np.ones(levels.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    counts = np.stack(
        [weight @ (voted & (levels == level)) for level in range(1, n_levels + 1)], axis=1
    )
    totals = counts.sum(axis=1, keepdims=True)
    uniform = np.full_like(counts, 1.0 / n_levels)
    return np.asarray(np.where(totals > 0, counts / np.maximum(totals, 1e-12), uniform))


def histogram_points(votes: VoteMatrix) -> FloatArray:
    """Shape (P, K): the square roots of the histogram of each item.

    The Euclidean distance between two such points is the Hellinger distance of the two
    histograms, up to a factor: the chord of the Fisher-Rao arc on the simplex.
    """
    return np.sqrt(item_histograms(votes))


def profile_points(votes: VoteMatrix, dims: int = 3) -> FloatArray:
    """Shape (P, dims): each item as its column of levels, on ``dims`` principal axes.

    A missing cell takes the mean of its item, then the columns are centred: two items
    are close when the same voters stand above or below the mean on both.
    """
    levels, voted = _voted(votes)
    values = np.where(voted, levels, 0).astype(np.float64)
    counts = voted.sum(axis=0)
    means = np.where(counts > 0, values.sum(axis=0) / np.maximum(counts, 1), 0.0)
    columns = (np.where(voted, values, means) - means).T
    dims = min(dims, *columns.shape)
    return np.asarray(PCA(dims, svd_solver="full").fit_transform(columns), dtype=np.float64)


def spectral_item_points(votes: VoteMatrix, dims: int = 3) -> FloatArray:
    """Shape (P, dims): the leading item vectors of the spectral embedding, unit rows."""
    embedding = spectral_embedding(votes, n_voter_components=dims, n_item_components=dims)
    vectors = np.asarray(embedding.item_vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.asarray(vectors / np.where(norms > 0, norms, 1.0), dtype=np.float64)


def group_histogram_points(votes: VoteMatrix, memberships: FloatArray) -> FloatArray:
    """Shape (P, Q * K): one histogram of each item per group, weighted by the group sizes.

    The squared distance between two items is the sum over the groups of the squared
    Hellinger distance of their histograms in that group, times the share of the group.

    Args:
        votes: The vote matrix.
        memberships: Shape (M, Q): the membership of each voter to each group, hard or soft.
    """
    memberships = np.asarray(memberships, dtype=np.float64)
    shares = memberships.sum(axis=0) / memberships.sum()
    parts = [
        np.sqrt(shares[group] * item_histograms(votes, memberships[:, group]))
        for group in range(memberships.shape[1])
    ]
    return np.asarray(np.hstack(parts), dtype=np.float64)


def item_points(votes: VoteMatrix, space: str) -> FloatArray:
    """The items in one of :data:`ITEM_SPACES`."""
    if space == "histogram":
        return histogram_points(votes)
    if space == "profile":
        return profile_points(votes)
    if space == "spectral":
        return spectral_item_points(votes)
    raise ValueError(f"unknown space {space!r}")


@dataclass(frozen=True, eq=False)
class ItemClusters:
    """What HDBSCAN says of a set of points.

    Attributes:
        labels: The cluster of each point; -1 is noise.
        strength: How firmly each point belongs to its cluster, from 0 to 1; 0 for noise.
    """

    labels: IntArray
    strength: FloatArray

    @property
    def n_clusters(self) -> int:
        """The number of clusters, noise excluded."""
        return len(np.unique(self.labels[self.labels >= 0]))

    @property
    def noise_share(self) -> float:
        """The share of points left as noise."""
        return float(np.mean(self.labels < 0))


def cluster_items(
    points: FloatArray, min_cluster_size: int = 5, *, allow_single_cluster: bool = True
) -> ItemClusters:
    """HDBSCAN on points, with the Euclidean distance.

    Also used on the voters in the notebooks: the name says what the study adds, the
    function does not care what the rows are.
    """
    model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        allow_single_cluster=allow_single_cluster,
        copy=True,
    )
    labels = np.asarray(model.fit_predict(points), dtype=np.int64)
    return ItemClusters(labels, np.asarray(model.probabilities_, dtype=np.float64))


def fit_mixed(
    votes: VoteMatrix,
    n_groups: int,
    n_blocks: int,
    seed: int = 0,
    *,
    start: Any | None = None,
    max_iterations: int = 200,
) -> Any:
    """The mixed-membership model at a given shape, started from a single-membership one.

    The mixed-membership model has no criterion that chooses its shape: the caller gives
    it, for example the shape the ICL chose for the latent block model. ``start`` is that
    latent block model when it is already at hand; otherwise it is estimated here.

    Returns:
        A ``MixedCoclustering``: memberships of the voters and of the items, roles.
    """
    if start is None:
        single = LatentBlockModel(
            n_groups=n_groups, n_blocks=n_blocks, initialization=SpectralStart()
        )
        start = single.estimate(votes, seed=seed).value
    mixed = MixedMembershipBlockModel(
        n_groups=n_groups,
        n_blocks=n_blocks,
        n_starts=1,
        max_iterations=max_iterations,
        initialization=FixedStart.from_coclustering(start),
    )
    return mixed.estimate(votes, seed=seed).value
