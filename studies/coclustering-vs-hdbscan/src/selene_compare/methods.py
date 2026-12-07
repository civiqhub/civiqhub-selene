# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The two methods: the latent block model of the engine and HDBSCAN of scikit-learn.

Each returns the labels of the voters and what it needs to predict held-out votes.
HDBSCAN marks its noise points with -1.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import HDBSCAN

from civiqhub_selene.blocks import LatentBlockModel, SpectralStart, VoteMatrix
from selene_compare.representations import l1_distances, pca_points, spectral_points

__all__ = [
    "PRIMARY",
    "BlockFit",
    "HdbscanConfig",
    "block_model",
    "fit_block_model",
    "fit_hdbscan",
    "hdbscan_grid",
]

IntArray = NDArray[np.int64]

GROUPS = (1, 2, 3, 4, 5)
BLOCKS = (1, 2, 3)


@dataclass(frozen=True)
class BlockFit:
    """The result of the block model whose shape the ICL chose."""

    labels: IntArray
    n_groups: int
    n_blocks: int
    value: Any


def block_model(n_groups: int, n_blocks: int) -> LatentBlockModel:
    return LatentBlockModel(n_groups=n_groups, n_blocks=n_blocks, initialization=SpectralStart())


def fit_block_model(
    votes: VoteMatrix,
    seed: int,
    groups: tuple[int, ...] = GROUPS,
    blocks: tuple[int, ...] = BLOCKS,
) -> BlockFit:
    """Fit every shape of the grid and keep the one of largest ICL."""
    best: BlockFit | None = None
    best_icl = -np.inf
    for n_groups in groups:
        for n_blocks in blocks:
            value = block_model(n_groups, n_blocks).estimate(votes, seed=seed).value
            icl = getattr(value, "integrated_likelihood", None)
            if icl is None or icl <= best_icl:
                continue
            best_icl = icl
            labels = np.asarray(value.groups.labels, dtype=np.int64)
            best = BlockFit(labels, n_groups, n_blocks, value)
    if best is None:
        raise RuntimeError("no shape of the grid gave a value")
    return best


@dataclass(frozen=True)
class HdbscanConfig:
    """One configuration of HDBSCAN: a representation and its settings."""

    representation: str
    min_cluster_size: int
    allow_single_cluster: bool

    @property
    def key(self) -> str:
        """A short name, for example ``pca3/15/single``."""
        single = "single" if self.allow_single_cluster else "multi"
        return f"{self.representation}/{self.min_cluster_size}/{single}"


PRIMARY = HdbscanConfig("pca3", 15, True)
"""The primary configuration, fixed in ``PROTOCOL.md`` before the full run."""


def hdbscan_grid() -> tuple[HdbscanConfig, ...]:
    """Every configuration of the protocol."""
    return tuple(
        HdbscanConfig(representation, size, single)
        for representation in ("l1", "pca3", "spectral3")
        for size in (5, 15, 30)
        for single in (False, True)
    )


def _represent(votes: VoteMatrix, representation: str) -> tuple[NDArray[np.float64], str]:
    if representation == "l1":
        return l1_distances(votes), "precomputed"
    if representation == "pca3":
        return pca_points(votes, 3), "euclidean"
    if representation == "spectral3":
        return spectral_points(votes, 3), "euclidean"
    raise ValueError(f"unknown representation {representation!r}")


def fit_hdbscan(
    votes: VoteMatrix,
    config: HdbscanConfig,
    cache: dict[str, tuple[NDArray[np.float64], str]] | None = None,
) -> IntArray:
    """Labels of HDBSCAN on the voters; -1 is noise. ``cache`` keeps the representations."""
    if cache is not None and config.representation in cache:
        points, metric = cache[config.representation]
    else:
        points, metric = _represent(votes, config.representation)
        if cache is not None:
            cache[config.representation] = (points, metric)
    model = HDBSCAN(
        min_cluster_size=config.min_cluster_size,
        metric=metric,
        allow_single_cluster=config.allow_single_cluster,
        copy=True,
    )
    return np.asarray(model.fit_predict(points), dtype=np.int64)
