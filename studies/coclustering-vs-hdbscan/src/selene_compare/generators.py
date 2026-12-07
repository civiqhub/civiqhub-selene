# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Synthetic collectives with a known truth on the voters. These are not real data.

Four generators call ``make_votes`` of the engine (a latent block model); three others draw
the votes from a graded response model on continuous ideal points, which a block model does
not describe, so that the comparison is not played on the home ground of one method.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from civiqhub_selene.blocks import VoteMatrix
from civiqhub_selene.blocks.synthetic import (
    DEFAULT_LATENT_MEAN,
    DEFAULT_LATENT_SPREAD,
    DEFAULT_VOTE_RATE,
    make_votes,
    single_memberships,
)

__all__ = ["GENERATORS", "Collective", "draw"]

N_LEVELS = 5
_GRM_THRESHOLDS = (-1.5, -0.5, 0.5, 1.5)
_GRM_VOTE_RATE = 0.7


@dataclass(frozen=True)
class Collective:
    """A synthetic collective and its truth.

    Attributes:
        name: The generator.
        seed: The seed of the draw.
        votes: The vote matrix.
        truth: The planted group of each voter, or ``None`` when there are no groups.
    """

    name: str
    seed: int
    votes: VoteMatrix
    truth: NDArray[np.int64] | None

    @property
    def n_true_groups(self) -> int:
        """The number of planted groups, 1 when there are none."""
        return 1 if self.truth is None else int(self.truth.max()) + 1


def _sizes(n_voters: int, n_groups: int) -> tuple[int, ...]:
    base, extra = divmod(n_voters, n_groups)
    return tuple(base + (1 if g < extra else 0) for g in range(n_groups))


def _block_items(n_items: int) -> NDArray[np.float64]:
    return single_memberships(_sizes(n_items, 2))


def _planted(
    n_voters: int,
    n_items: int,
    seed: int,
    *,
    rate_scale: float = 1.0,
    pull: float = 0.0,
    mixed_share: float = 0.0,
) -> tuple[VoteMatrix, NDArray[np.int64]]:
    voters = single_memberships(_sizes(n_voters, 3)).copy()
    truth = voters.argmax(axis=1).astype(np.int64)
    if mixed_share > 0:
        rng = np.random.default_rng(10_000 + seed)
        chosen = rng.choice(n_voters, size=round(mixed_share * n_voters), replace=False)
        for i in chosen:
            other = (truth[i] + 1 + rng.integers(2)) % 3
            voters[i] = 0.0
            voters[i, truth[i]] = 0.6
            voters[i, other] = 0.4
    rate = np.asarray(DEFAULT_VOTE_RATE) * rate_scale
    mean = 3.0 + (1.0 - pull) * (np.asarray(DEFAULT_LATENT_MEAN) - 3.0)
    votes, _ = make_votes(
        voters,
        _block_items(n_items),
        vote_rate=rate,
        latent_mean=mean,
        latent_spread=DEFAULT_LATENT_SPREAD,
        n_levels=N_LEVELS,
        seed=seed,
    )
    return votes, truth


def _null(n_voters: int, n_items: int, seed: int) -> VoteMatrix:
    votes, _ = make_votes(
        single_memberships((n_voters,)),
        single_memberships((n_items,)),
        vote_rate=((0.7,),),
        latent_mean=((3.0,),),
        latent_spread=((1.0,),),
        n_levels=N_LEVELS,
        seed=seed,
    )
    return votes


def _graded(ideal: NDArray[np.float64], n_items: int, rng: np.random.Generator) -> VoteMatrix:
    """Votes of a graded response model: level = 1 + thresholds below ``ideal @ a + noise``.

    Every cell is shown; 30 % of them, at random, are abstentions.
    """
    n_voters, dims = ideal.shape
    loadings = rng.normal(0.0, 1.0, size=(n_items, dims))
    loadings *= rng.uniform(0.8, 2.0, size=(n_items, 1)) / np.linalg.norm(
        loadings, axis=1, keepdims=True
    )
    latent = ideal @ loadings.T + rng.normal(0.0, 1.0, size=(n_voters, n_items))
    levels = 1 + np.searchsorted(_GRM_THRESHOLDS, latent)
    voted = rng.random((n_voters, n_items)) < _GRM_VOTE_RATE
    return VoteMatrix.from_arrays(np.where(voted, levels, 0).astype(np.int64))


def _continuum(n_voters: int, n_items: int, seed: int) -> VoteMatrix:
    rng = np.random.default_rng(seed)
    return _graded(rng.normal(0.0, 1.0, size=(n_voters, 1)), n_items, rng)


def _blobs(n_voters: int, n_items: int, seed: int) -> tuple[VoteMatrix, NDArray[np.int64]]:
    rng = np.random.default_rng(seed)
    truth = np.repeat(np.arange(3), _sizes(n_voters, 3)).astype(np.int64)
    angles = 2 * np.pi * np.arange(3) / 3
    centres = 1.5 * np.column_stack([np.cos(angles), np.sin(angles)])
    ideal = centres[truth] + rng.normal(0.0, 0.5, size=(n_voters, 2))
    return _graded(ideal, n_items, rng), truth


def _moons(n_voters: int, n_items: int, seed: int) -> tuple[VoteMatrix, NDArray[np.int64]]:
    rng = np.random.default_rng(seed)
    truth = np.repeat(np.arange(2), _sizes(n_voters, 2)).astype(np.int64)
    angle = rng.uniform(0.0, np.pi, size=n_voters)
    upper = np.column_stack([np.cos(angle), np.sin(angle)])
    lower = np.column_stack([1.0 - np.cos(angle), 0.5 - np.sin(angle)])
    ideal = np.where(truth[:, None] == 0, upper, lower) - np.array([0.5, 0.25])
    ideal = 1.6 * ideal + rng.normal(0.0, 0.1, size=(n_voters, 2))
    return _graded(ideal, n_items, rng), truth


Draw = Callable[[int, int, int], tuple[VoteMatrix, NDArray[np.int64] | None]]

GENERATORS: dict[str, Draw] = {
    "planted": lambda m, p, s: _planted(m, p, s),
    "planted_sparse": lambda m, p, s: _planted(m, p, s, rate_scale=0.25),
    "planted_weak": lambda m, p, s: _planted(m, p, s, pull=0.5),
    "mixed": lambda m, p, s: _planted(m, p, s, mixed_share=0.4),
    "null": lambda m, p, s: (_null(m, p, s), None),
    "continuum": lambda m, p, s: (_continuum(m, p, s), None),
    "blobs_2d": _blobs,
    "moons_2d": _moons,
}
"""The generators of the protocol, by name: ``(n_voters, n_items, seed) -> (votes, truth)``."""


def draw(name: str, n_voters: int = 300, n_items: int = 40, seed: int = 0) -> Collective:
    """Draw the collective ``name`` of the protocol."""
    votes, truth = GENERATORS[name](n_voters, n_items, seed)
    return Collective(name, seed, votes, truth)
