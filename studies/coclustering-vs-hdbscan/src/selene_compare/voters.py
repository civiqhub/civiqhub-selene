# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The voters side of the notebooks: several lenses for HDBSCAN, and a reading of camps.

The protocol of the study fixed one representation of the voters before its run. The
notebooks explore: they look at the voters through several low-dimensional lenses, because
whether HDBSCAN sees two camps depends on the number of axes it is given.
"""

import numpy as np
from numpy.typing import NDArray

from civiqhub_selene.blocks import VoteMatrix
from civiqhub_selene.blocks.spectral import spectral_embedding
from selene_compare.items import cluster_items
from selene_compare.representations import pca_points, spectral_points

__all__ = ["VOTER_LENSES", "camps_seen", "voter_lens"]

FloatArray = NDArray[np.float64]

VOTER_LENSES = ("pca1", "pca2", "pca3", "spectral2", "spectral3", "spectral3_unit")
"""``pcaN``: N principal axes of the mean-imputed levels. ``spectralN``: the N leading voter
vectors of the spectral embedding of the engine. ``spectral3_unit``: the same with unit
rows, the representation the protocol calls ``spectral3``."""


def voter_lens(votes: VoteMatrix, lens: str) -> FloatArray:
    """The voters through one of :data:`VOTER_LENSES`."""
    if lens.startswith("pca"):
        return pca_points(votes, int(lens[3:]))
    if lens == "spectral3_unit":
        return spectral_points(votes, 3)
    if lens.startswith("spectral"):
        dims = int(lens[8:])
        embedding = spectral_embedding(votes, n_voter_components=dims, n_item_components=dims)
        return np.asarray(embedding.voter_vectors, dtype=np.float64)
    raise ValueError(f"unknown lens {lens!r}")


def camps_seen(votes: VoteMatrix, min_cluster_size: int = 15) -> dict[str, int]:
    """The number of clusters HDBSCAN finds through each lens; it may find a single one.

    Read together: when no lens shows two clusters or more, the voters form one cloud,
    however a partition method cuts it.
    """
    return {
        lens: cluster_items(voter_lens(votes, lens), min_cluster_size).n_clusters
        for lens in VOTER_LENSES
    }
