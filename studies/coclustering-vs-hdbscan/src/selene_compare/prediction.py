# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Prediction of held-out votes: the common ground of the two methods.

A held-out cell is predicted by its state: abstention (0) or a level (1 to K). The block
model gives the probability of the state from the co-cluster of the cell. A partition of
the voters gives it from the states of the item inside the cluster of the voter, with an
add-half smoothing; a noise point, and the baseline without groups, use the states of the
item over all voters.
"""

import numpy as np
from numpy.typing import NDArray

from civiqhub_selene.blocks import VoteMatrix

__all__ = ["hold_out_cells", "partition_log_probability"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

SMOOTHING = 0.5


def hold_out_cells(votes: VoteMatrix, share: float = 0.1, seed: int = 0) -> BoolArray:
    """A random ``share`` of the shown cells."""
    shown = np.asarray(votes.shown, dtype=bool)
    rng = np.random.default_rng(seed)
    cells = np.flatnonzero(shown)
    chosen = rng.choice(cells, size=max(1, round(share * cells.size)), replace=False)
    mask = np.zeros(shown.size, dtype=bool)
    mask[chosen] = True
    return mask.reshape(shown.shape)


def _state_shares(states: IntArray, used: BoolArray, n_states: int) -> FloatArray:
    """Smoothed shares of each state per item, from the cells ``used``. Shape (P, S)."""
    counts = np.zeros((states.shape[1], n_states))
    for state in range(n_states):
        counts[:, state] = ((states == state) & used).sum(axis=0)
    counts += SMOOTHING
    return counts / counts.sum(axis=1, keepdims=True)


def partition_log_probability(
    train: VoteMatrix, labels: IntArray, held_out: BoolArray
) -> FloatArray:
    """Log-probability of the state of each held-out cell under a partition of the voters.

    ``train`` is the matrix where the held-out cells are not shown; their levels are still in
    it, to be predicted. Pass labels all equal to -1 for the baseline without groups.
    """
    states = np.asarray(train.levels, dtype=np.int64)
    used = np.asarray(train.shown, dtype=bool)
    n_states = int(train.n_levels) + 1
    marginal = _state_shares(states, used, n_states)
    table = np.repeat(marginal[None, :, :], states.shape[0], axis=0)
    for cluster in np.unique(labels[labels >= 0]):
        rows = labels == cluster
        shares = _state_shares(states[rows], used[rows], n_states)
        table[rows] = shares[None, :, :]
    rows, columns = np.nonzero(held_out)
    return np.log(table[rows, columns, states[rows, columns]])
