# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Designed synthetic collectives with a known truth on the voters and on the items.

These are not real data. The collectives of ``generators.py`` serve the protocol on the
voters and stay as they are; the designs below serve the exploratory notebooks, which
study the blocks of items and the bridging scores. A design names the regime of each
block of items: three groups of voters (two camps and a centre) answer each block in a
way that is written in :data:`BLOCKS`.
"""

from dataclasses import dataclass
from math import erf, sqrt

import numpy as np
from numpy.typing import NDArray

from civiqhub_selene.blocks import VoteMatrix
from civiqhub_selene.blocks.synthetic import make_votes, single_memberships

__all__ = [
    "BLOCKS",
    "DESIGNS",
    "GROUP_NAMES",
    "Design",
    "draw_design",
    "draw_gradient",
    "draw_ideal_points",
    "thin_by_voter",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

N_LEVELS = 5
GROUP_NAMES = ("camp A", "camp B", "centre")

BLOCKS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "adopt": ((4.4, 4.4, 4.2), (0.7, 0.7, 0.7)),
    "adopt_mild": ((3.7, 3.7, 3.5), (0.7, 0.7, 0.7)),
    "reject": ((1.6, 1.6, 1.8), (0.7, 0.7, 0.7)),
    "cleave_a": ((4.6, 1.4, 3.0), (0.6, 0.6, 1.0)),
    "cleave_b": ((1.4, 4.6, 3.0), (0.6, 0.6, 1.0)),
    "debate": ((3.0, 3.0, 3.0), (1.4, 1.4, 1.4)),
}
"""The regimes a block of items can follow: the latent mean of each group on the axis of
levels from 1 to 5, then the latent spread of each group.

``cleave_a`` and ``cleave_b`` mirror each other: with two camps of the same size, their
items have the same histogram of votes, and only who approves tells them apart.
"""

DESIGNS: dict[str, tuple[str, ...]] = {
    "regimes": ("adopt", "reject", "cleave_a"),
    "mirror": ("adopt", "reject", "cleave_a", "cleave_b", "debate"),
    "two_tone": ("cleave_a", "cleave_b", "adopt", "adopt_mild"),
    "polarised": ("cleave_a", "cleave_b", "reject", "debate", "adopt_mild"),
    "null": ("debate",),
}
"""The blocks of each design, in the order of the items.

``regimes``: three blocks with three different histograms. ``mirror``: two blocks share a
histogram. ``two_tone``: two mirror blocks and two shades of approval. ``polarised``: two
camps that oppose on most items, with a few items every group mildly approves. ``null``:
one block that every group answers alike, so no groups can be found.
"""


@dataclass(frozen=True, eq=False)
class Design:
    """A designed collective and its truth.

    Attributes:
        name: The design.
        seed: The seed of the draw.
        votes: The vote matrix.
        voter_memberships: Shape (M, Q): the planted membership of each voter.
        item_memberships: Shape (P, L): the planted membership of each item, or ``None``
            when the items form no blocks.
        block_names: The regime of each block, a key of :data:`BLOCKS`.
        approval: Shape (Q, P): the probability that a voter of each group approves each
            item, that is, votes one of the two highest levels when it votes.
    """

    name: str
    seed: int
    votes: VoteMatrix
    voter_memberships: FloatArray
    item_memberships: FloatArray | None
    block_names: tuple[str, ...]
    approval: FloatArray

    @property
    def voter_truth(self) -> IntArray:
        """The main planted group of each voter."""
        return np.asarray(self.voter_memberships.argmax(axis=1), dtype=np.int64)

    @property
    def item_truth(self) -> IntArray | None:
        """The main planted block of each item, or ``None`` when there are no blocks."""
        if self.item_memberships is None:
            return None
        return np.asarray(self.item_memberships.argmax(axis=1), dtype=np.int64)


def _sizes(total: int, shares: tuple[float, ...]) -> tuple[int, ...]:
    """Integer sizes that sum to ``total`` and follow ``shares`` (largest remainders)."""
    exact = np.asarray(shares, dtype=np.float64) / float(np.sum(shares)) * total
    sizes = np.floor(exact).astype(int)
    for index in np.argsort(-(exact - sizes), kind="stable")[: total - int(sizes.sum())]:
        sizes[index] += 1
    return tuple(int(size) for size in sizes)


def _normal_cdf(values: FloatArray) -> FloatArray:
    cdf = np.vectorize(lambda value: 0.5 * (1.0 + erf(value / sqrt(2.0))))
    return np.asarray(cdf(values), dtype=np.float64)


def _approval(mean: FloatArray, spread: FloatArray) -> FloatArray:
    """Probability of one of the two highest of five levels: the opinion is above 3.5."""
    return _normal_cdf((mean - (N_LEVELS - 1.5)) / spread)


def _spread_rows(
    memberships: FloatArray, share: float, rng: np.random.Generator, weight: float
) -> FloatArray:
    """Give ``share`` of the rows a second cluster: ``weight`` on theirs, the rest on another."""
    out = memberships.copy()
    n_rows, n_clusters = out.shape
    if share <= 0 or n_clusters < 2:
        return out
    chosen = rng.choice(n_rows, size=round(share * n_rows), replace=False)
    for row in chosen:
        own = int(out[row].argmax())
        other = (own + 1 + int(rng.integers(n_clusters - 1))) % n_clusters
        out[row] = 0.0
        out[row, own] = weight
        out[row, other] = 1.0 - weight
    return out


def draw_design(
    name: str,
    n_voters: int = 300,
    n_items: int = 60,
    seed: int = 0,
    *,
    group_shares: tuple[float, float, float] = (1.0, 1.0, 1.0),
    block_shares: tuple[float, ...] | None = None,
    vote_rate: float = 0.7,
    mixed_voters: float = 0.0,
    mixed_items: float = 0.0,
) -> Design:
    """Draw the design ``name`` from the latent block model of the engine.

    Args:
        name: A key of :data:`DESIGNS`.
        n_voters: The number of voters.
        n_items: The number of items.
        seed: The seed of every draw.
        group_shares: The relative sizes of camp A, camp B and the centre.
        block_shares: The relative sizes of the blocks, equal by default.
        vote_rate: The share of cells that carry a vote, the same in every co-cluster.
        mixed_voters: The share of voters who follow a second group on some blocks, with
            memberships 0.6 and 0.4.
        mixed_items: The share of items whose cells follow a second block half of the time.
    """
    block_names = DESIGNS[name]
    n_blocks = len(block_names)
    rng = np.random.default_rng(50_000 + seed)
    if name == "null":
        voters = single_memberships((n_voters,))
        mean = np.array([[3.0]])
        spread = np.array([[1.0]])
    else:
        voters = single_memberships(_sizes(n_voters, group_shares))
        mean = np.array([BLOCKS[block][0] for block in block_names]).T
        spread = np.array([BLOCKS[block][1] for block in block_names]).T
    voters = _spread_rows(voters, mixed_voters, rng, 0.6)
    shares = block_shares if block_shares is not None else (1.0,) * n_blocks
    items = single_memberships(_sizes(n_items, shares))
    items = _spread_rows(items, mixed_items, rng, 0.5)
    votes, _ = make_votes(
        voters,
        items,
        vote_rate=np.full(mean.shape, vote_rate),
        latent_mean=mean,
        latent_spread=spread,
        n_levels=N_LEVELS,
        seed=seed,
    )
    approval = _approval(mean, spread) @ items.T
    return Design(name, seed, votes, voters, items, block_names, approval)


def draw_gradient(
    n_voters: int = 300,
    n_items: int = 60,
    seed: int = 0,
    *,
    vote_rate: float = 0.7,
    tilt: float = 1.6,
) -> Design:
    """Two camps and a centre, and items with no blocks: a gradient from one camp to the other.

    The item ``j`` has a tilt ``t_j`` regularly spaced from -1 to 1: camp A stands at
    ``3 + tilt * t_j``, camp B at ``3 - tilt * t_j``, and the centre at 3. Each item is a
    block of its own, so no partition of the items is the truth.
    """
    voters = single_memberships(_sizes(n_voters, (1.0, 1.0, 1.0)))
    steps = np.linspace(-1.0, 1.0, n_items)
    mean = np.vstack([3.0 + tilt * steps, 3.0 - tilt * steps, np.full(n_items, 3.0)])
    spread = np.vstack([np.full(n_items, 0.7), np.full(n_items, 0.7), np.full(n_items, 1.0)])
    votes, _ = make_votes(
        voters,
        np.eye(n_items),
        vote_rate=np.full(mean.shape, vote_rate),
        latent_mean=mean,
        latent_spread=spread,
        n_levels=N_LEVELS,
        seed=seed,
    )
    return Design("gradient", seed, votes, voters, None, (), _approval(mean, spread))


def draw_ideal_points(
    n_voters: int = 300,
    n_items: int = 60,
    seed: int = 0,
    *,
    camps: bool = True,
    camp_share: float = 0.5,
    vote_rate: float = 1.0,
) -> tuple[VoteMatrix, FloatArray, FloatArray, FloatArray]:
    """Votes of an ideal-point model, which no block model describes.

    The voter ``i`` stands at ``x_i`` on one axis: with ``camps``, two camps around -1 and
    +1 (standard deviation 0.35), the first holding ``camp_share`` of the voters; otherwise
    one normal cloud of the overall spread of two even camps.
    The item ``j`` has a slope ``a_j``, how much it divides along the axis, and an
    intercept ``b_j``, how much everyone likes it. The opinion is ``a_j * x_i + b_j +
    noise`` and the level is 1 plus the number of thresholds -1.5, -0.5, 0.5 and 1.5 below
    it. This is the shape of the model behind Community Notes, where the intercept of a
    note is its bridging score.

    Returns:
        The votes, the positions ``x``, the slopes ``a`` and the intercepts ``b``.
    """
    rng = np.random.default_rng(seed)
    if camps:
        side = np.where(np.arange(n_voters) < round(camp_share * n_voters), -1.0, 1.0)
        positions = side + rng.normal(0.0, 0.35, size=n_voters)
    else:
        positions = rng.normal(0.0, float(np.hypot(1.0, 0.35)), size=n_voters)
    slopes = rng.normal(0.0, 1.0, size=n_items)
    intercepts = rng.normal(0.0, 0.8, size=n_items)
    opinion = np.outer(positions, slopes) + intercepts + rng.normal(size=(n_voters, n_items))
    levels = 1 + np.searchsorted((-1.5, -0.5, 0.5, 1.5), opinion)
    shown = rng.random((n_voters, n_items)) < vote_rate
    votes = VoteMatrix.from_arrays(np.where(shown, levels, 0).astype(np.int64), shown=shown)
    return votes, positions, slopes, intercepts


def thin_by_voter(
    votes: VoteMatrix, seed: int = 0, *, low: float = 0.15, high: float = 1.0
) -> tuple[VoteMatrix, FloatArray]:
    """Hide cells so that each voter keeps its own share of them, uniform from ``low`` to ``high``.

    A hidden cell is not shown: it is not an abstention. Platforms where each voter sees a
    few items look like this, and it lets a study tell a voter between two camps from a
    voter who simply voted little.

    Returns:
        The thinned votes and the share each voter kept.
    """
    rng = np.random.default_rng(90_000 + seed)
    levels = np.asarray(votes.levels, dtype=np.int64)
    shown = np.asarray(votes.shown, dtype=bool)
    kept_share = rng.uniform(low, high, size=levels.shape[0])
    kept = shown & (rng.random(levels.shape) < kept_share[:, None])
    return VoteMatrix.from_arrays(np.where(kept, levels, 0), shown=kept), kept_share
