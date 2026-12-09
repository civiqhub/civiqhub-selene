# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Agreement of a partition with the truth, under the three conventions for noise."""

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

__all__ = ["NOISE_CONVENTIONS", "agreement", "n_clusters", "noise_share", "relabel_noise"]

IntArray = NDArray[np.int64]

NOISE_CONVENTIONS = ("noise_as_cluster", "noise_as_singletons", "clustered_only")


def n_clusters(labels: IntArray) -> int:
    """The number of clusters, noise excluded."""
    return len(np.unique(labels[labels >= 0]))


def noise_share(labels: IntArray) -> float:
    """The share of points left as noise."""
    return float(np.mean(labels < 0))


def relabel_noise(labels: IntArray, convention: str) -> IntArray:
    """Labels where noise follows ``convention``: one cluster, or one cluster per point."""
    out = np.asarray(labels, dtype=np.int64).copy()
    noise = out < 0
    top = int(out.max(initial=-1)) + 1
    if convention == "noise_as_cluster":
        out[noise] = top
    elif convention == "noise_as_singletons":
        out[noise] = top + np.arange(int(noise.sum()))
    else:
        raise ValueError(f"no relabelling for {convention!r}")
    return out


def agreement(truth: IntArray, labels: IntArray, convention: str) -> tuple[float, float, float]:
    """ARI, AMI and coverage of ``labels`` against ``truth`` under ``convention``.

    ``clustered_only`` scores the points that are not noise and returns their share as the
    coverage; it gives NaN scores when fewer than two points are clustered. The other
    conventions score every point, with a coverage of 1.
    """
    truth = np.asarray(truth)
    labels = np.asarray(labels)
    if convention == "clustered_only":
        kept = labels >= 0
        coverage = float(kept.mean())
        if kept.sum() < 2:
            return float("nan"), float("nan"), coverage
        return (
            float(adjusted_rand_score(truth[kept], labels[kept])),
            float(adjusted_mutual_info_score(truth[kept], labels[kept])),
            coverage,
        )
    relabelled = relabel_noise(labels, convention)
    return (
        float(adjusted_rand_score(truth, relabelled)),
        float(adjusted_mutual_info_score(truth, relabelled)),
        1.0,
    )
