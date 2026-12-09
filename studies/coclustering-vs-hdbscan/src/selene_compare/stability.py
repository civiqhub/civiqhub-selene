# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Stability by subsampling the voters (Ben-Hur, Elisseeff and Guyon 2002).

Two subsamples of a share of the voters, drawn without replacement, are clustered apart;
the ARI of the two partitions on the voters they share measures how stable the method is.
Drawing without replacement avoids the duplicate points of a bootstrap, which a density
method reads as dense regions.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import adjusted_rand_score

from civiqhub_selene.blocks import VoteMatrix
from selene_compare.metrics import relabel_noise

__all__ = ["subsample", "subsample_stability"]

IntArray = NDArray[np.int64]


def subsample(votes: VoteMatrix, rows: IntArray) -> VoteMatrix:
    """The matrix of the voters ``rows``, in that order."""
    levels = np.asarray(votes.levels)[rows]
    shown = np.asarray(votes.shown)[rows]
    return VoteMatrix.from_arrays(levels, shown=shown, item_scales=votes.item_scales)


def subsample_stability(
    votes: VoteMatrix,
    cluster: Callable[[VoteMatrix], IntArray],
    *,
    pairs: int = 5,
    share: float = 0.8,
    seed: int = 0,
) -> float:
    """Mean ARI over ``pairs`` pairs of subsamples, on their shared voters, noise as one cluster."""
    rng = np.random.default_rng(seed)
    n_voters = votes.levels.shape[0]
    size = round(share * n_voters)
    scores = []
    for _ in range(pairs):
        first = np.sort(rng.choice(n_voters, size=size, replace=False))
        second = np.sort(rng.choice(n_voters, size=size, replace=False))
        shared, in_first, in_second = np.intersect1d(first, second, return_indices=True)
        if shared.size < 2:
            continue
        labels_first = relabel_noise(cluster(subsample(votes, first)), "noise_as_cluster")
        labels_second = relabel_noise(cluster(subsample(votes, second)), "noise_as_cluster")
        scores.append(adjusted_rand_score(labels_first[in_first], labels_second[in_second]))
    return float(np.mean(scores)) if scores else float("nan")
