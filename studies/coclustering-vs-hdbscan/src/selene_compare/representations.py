# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The representations of the voters that HDBSCAN reads.

HDBSCAN needs points or distances and refuses missing values, so the choice of a
representation is part of the method. The protocol compares three.
"""

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA

from civiqhub_selene.blocks import VoteMatrix
from civiqhub_selene.blocks.spectral import spectral_embedding

__all__ = ["REPRESENTATIONS", "l1_distances", "pca_points", "spectral_points"]

FloatArray = NDArray[np.float64]


def _voted(votes: VoteMatrix) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    levels = np.asarray(votes.levels, dtype=np.int64)
    voted = (levels > 0) & np.asarray(votes.shown, dtype=bool)
    return levels, voted


def l1_distances(votes: VoteMatrix) -> FloatArray:
    """Mean absolute difference of levels over the items both voters voted on, over ``K - 1``.

    ``|a - b|`` is the number of thresholds ``t`` with ``a > t`` on one side only, so the sum
    over the shared items is a sum of matrix products, one per threshold. A pair with no
    shared item is at distance 1, the largest possible.
    """
    levels, voted = _voted(votes)
    n_levels = int(votes.n_levels)
    weights = voted.astype(np.float64)
    total = np.zeros((levels.shape[0], levels.shape[0]))
    for threshold in range(1, n_levels):
        above = (voted & (levels > threshold)).astype(np.float64)
        below = weights - above
        total += above @ below.T + below @ above.T
    shared = weights @ weights.T
    distances = np.where(shared > 0, total / np.maximum(shared, 1.0) / (n_levels - 1), 1.0)
    np.fill_diagonal(distances, 0.0)
    return distances


def pca_points(votes: VoteMatrix, dims: int = 3) -> FloatArray:
    """Levels with each missing cell set to the mean of its item, centred, on ``dims`` axes."""
    levels, voted = _voted(votes)
    values = np.where(voted, levels, 0).astype(np.float64)
    counts = voted.sum(axis=0)
    means = np.where(counts > 0, values.sum(axis=0) / np.maximum(counts, 1), 0.0)
    filled = np.where(voted, values, means) - means
    dims = min(dims, *filled.shape)
    return np.asarray(PCA(dims, svd_solver="full").fit_transform(filled), dtype=np.float64)


def spectral_points(votes: VoteMatrix, dims: int = 3) -> FloatArray:
    """The ``dims`` leading voter vectors of the spectral embedding of the engine, unit rows."""
    embedding = spectral_embedding(votes, n_voter_components=dims, n_item_components=dims)
    vectors = np.asarray(embedding.voter_vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.asarray(vectors / np.where(norms > 0, norms, 1.0), dtype=np.float64)


REPRESENTATIONS = ("l1", "pca3", "spectral3")
"""The representations of the protocol: ``l1`` is a distance matrix, the others are points."""
