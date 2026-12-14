# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The simulated world: groups, blocks, how each group votes on each block, who arrives.

A world is the truth the simulator draws from. It holds the mixed-membership ordinal block
model of the engine (``MixedMembershipBlockModel`` with ``OrdinalProbit``), plus what a
matrix does not have: time. Members and propositions arrive by Poisson processes, members
open sessions at their own pace, the feed shows them propositions, and the votes fall after
a delay. The tables of the co-clusters may change with time, and roles may drift: those are
the test inputs of the experiments (a ramp, a step, an impulse).

Time is counted in hours. Nothing here is real data.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from civiqhub_selene.blocks._arrays import FloatArray, IntArray
from civiqhub_selene.blocks.responses import OrdinalProbit, OrdinalProbitParameters
from civiqhub_selene.blocks.synthetic import (
    DEFAULT_LATENT_MEAN,
    DEFAULT_LATENT_SPREAD,
    DEFAULT_VOTE_RATE,
)

__all__ = [
    "N_LEVELS",
    "Cohort",
    "MembershipLaw",
    "Rate",
    "RoleDrift",
    "TableSchedule",
    "Tables",
    "World",
]

N_LEVELS = 5
"""Levels of the agreement scale, as in the engine: thresholds 1.5, 2.5, 3.5, 4.5."""

_RESPONSE = OrdinalProbit()


def _table(received: ArrayLike, name: str) -> FloatArray:
    table: FloatArray = np.array(received, dtype=np.float64)
    if table.ndim != 2 or 0 in table.shape:
        raise ValueError(f"{name} is a table (groups, blocks), got the shape {table.shape}")
    if not np.isfinite(table).all():
        raise ValueError(f"{name} holds finite numbers")
    table.setflags(write=False)
    return table


@dataclass(frozen=True, eq=False, init=False)
class Tables:
    """How each group answers each block: the ordinal probit of the engine.

    In the co-cluster ``(q, l)`` a shown cell carries a vote with the probability
    ``vote_rate[q, l]``; the vote is a latent normal opinion of mean ``latent_mean[q, l]``
    and spread ``latent_spread[q, l]`` cut at 1.5, 2.5, 3.5 and 4.5 into five levels.

    Attributes:
        vote_rate: Shape (Q, L), in (0, 1).
        latent_mean: Shape (Q, L), on the axis of levels from 1 to 5.
        latent_spread: Shape (Q, L), strictly positive.
    """

    vote_rate: FloatArray
    latent_mean: FloatArray
    latent_spread: FloatArray

    def __init__(
        self, vote_rate: ArrayLike, latent_mean: ArrayLike, latent_spread: ArrayLike
    ) -> None:
        rate = _table(vote_rate, "vote_rate")
        mean = _table(latent_mean, "latent_mean")
        spread = _table(latent_spread, "latent_spread")
        if not rate.shape == mean.shape == spread.shape:
            raise ValueError("vote_rate, latent_mean and latent_spread have the same shape")
        if ((rate <= 0) | (rate >= 1)).any():
            raise ValueError("a vote rate is strictly between 0 and 1")
        if (spread <= 0).any():
            raise ValueError("a latent spread is strictly positive")
        object.__setattr__(self, "vote_rate", rate)
        object.__setattr__(self, "latent_mean", mean)
        object.__setattr__(self, "latent_spread", spread)

    @property
    def shape(self) -> tuple[int, int]:
        """(Q, L): groups and blocks."""
        n_groups, n_blocks = self.vote_rate.shape
        return n_groups, n_blocks

    @classmethod
    def default(cls) -> "Tables":
        """The default tables of the engine, for three groups and two blocks."""
        return cls(DEFAULT_VOTE_RATE, DEFAULT_LATENT_MEAN, DEFAULT_LATENT_SPREAD)

    @classmethod
    def separated(
        cls,
        n_groups: int,
        n_blocks: int,
        *,
        separation: float = 1.6,
        spread: float = 0.7,
        seed: int = 0,
    ) -> "Tables":
        """Tables in which every group has its own profile over the blocks.

        Each mean is the neutral level 3 moved by ``separation`` up, down or not at all,
        with the signs drawn so that no two groups and no two blocks have the same
        profile. The vote rates are drawn uniformly in [0.4, 0.9].

        Raises:
            ValueError: If no distinct profiles are found in 1 000 draws.
        """
        rng = np.random.default_rng(seed)
        for _ in range(1000):
            signs = rng.integers(-1, 2, size=(n_groups, n_blocks))
            rows = {tuple(row) for row in signs}
            columns = {tuple(column) for column in signs.T}
            if len(rows) == n_groups and (n_blocks == 1 or len(columns) == n_blocks):
                break
        else:
            raise ValueError(f"no distinct profiles for {n_groups} groups and {n_blocks} blocks")
        rates = rng.uniform(0.4, 0.9, size=(n_groups, n_blocks))
        means = 3.0 + separation * signs
        return cls(rates, means, np.full((n_groups, n_blocks), spread))

    def parameters(self) -> OrdinalProbitParameters:
        """The same tables as parameters of the response model of the engine."""
        return OrdinalProbitParameters(
            self.vote_rate,
            self.latent_mean,
            self.latent_spread,
            np.arange(1, N_LEVELS, dtype=np.float64) + 0.5,
        )

    def state_probabilities(self) -> FloatArray:
        """Shape (Q, L, K + 1): the probability of each state of a shown cell.

        State 0 is a shown cell without a vote, state ``k`` a vote at level ``k``. Computed
        by the engine, so that the simulator and the estimators share one law.
        """
        probabilities: FloatArray = np.exp(_RESPONSE.log_probabilities(self.parameters()))
        return probabilities

    def mix(self, other: "Tables", weight: float) -> "Tables":
        """The tables ``(1 - weight) * self + weight * other``, entry by entry."""
        if self.shape != other.shape:
            raise ValueError("tables of different shapes do not mix")
        return Tables(
            (1 - weight) * self.vote_rate + weight * other.vote_rate,
            (1 - weight) * self.latent_mean + weight * other.latent_mean,
            (1 - weight) * self.latent_spread + weight * other.latent_spread,
        )

    def with_mean(self, group: int, block: int, mean: float) -> "Tables":
        """The same tables with one latent mean changed."""
        means = self.latent_mean.copy()
        means[group, block] = mean
        return Tables(self.vote_rate, means, self.latent_spread)


@dataclass(frozen=True, eq=False)
class TableSchedule:
    """Tables that change at given times: ``tables[k]`` holds from ``times[k]`` on.

    A ramp is a schedule with many small steps: see :meth:`ramp`.

    Attributes:
        times: Increasing, the first one 0.
        tables: One per time, all of the same shape.
    """

    times: tuple[float, ...]
    tables: tuple[Tables, ...]

    def __post_init__(self) -> None:
        if not self.times or len(self.times) != len(self.tables):
            raise ValueError("a schedule has one table per time, and at least one")
        if self.times[0] != 0 or any(
            b <= a for a, b in zip(self.times, self.times[1:], strict=False)
        ):
            raise ValueError("the times of a schedule start at 0 and increase")
        if len({tables.shape for tables in self.tables}) != 1:
            raise ValueError("the tables of a schedule have one shape")

    @classmethod
    def constant(cls, tables: Tables) -> "TableSchedule":
        """The same tables at every time."""
        return cls((0.0,), (tables,))

    @classmethod
    def step(cls, before: Tables, after: Tables, at: float) -> "TableSchedule":
        """``before`` until ``at``, ``after`` from then on."""
        return cls((0.0, float(at)), (before, after))

    @classmethod
    def ramp(
        cls, before: Tables, after: Tables, start: float, end: float, steps: int = 64
    ) -> "TableSchedule":
        """``before`` until ``start``, then a linear ramp to ``after`` reached at ``end``."""
        if not 0 < start < end:
            raise ValueError("a ramp needs 0 < start < end")
        times = (0.0, *np.linspace(start, end, steps + 1)[1:].tolist())
        weights = np.linspace(0.0, 1.0, steps + 1)
        return cls(times, (before, *(before.mix(after, float(w)) for w in weights[1:])))

    @property
    def shape(self) -> tuple[int, int]:
        """(Q, L) of the true world."""
        return self.tables[0].shape

    def index_at(self, times: ArrayLike) -> IntArray:
        """The index of the tables in force at each time."""
        knots = np.asarray(self.times)
        index = np.searchsorted(knots, np.asarray(times, dtype=np.float64), "right") - 1
        clipped: IntArray = np.clip(index, 0, len(self.times) - 1).astype(np.int64)
        return clipped

    def at(self, time: float) -> Tables:
        """The tables in force at ``time``."""
        return self.tables[int(self.index_at([time])[0])]

    def state_probabilities(self) -> FloatArray:
        """Shape (n_times, Q, L, K + 1): the law of a cell under each tables."""
        return np.stack([tables.state_probabilities() for tables in self.tables])


@dataclass(frozen=True)
class MembershipLaw:
    """How the memberships of a newcomer are drawn, over the vertices of a simplex.

    With the probability ``pure``, a newcomer sits on one vertex, drawn with ``weights``.
    Otherwise it is mixed between two distinct vertices drawn with ``weights``: the first
    gets a share drawn uniformly in ``[main_low, main_high]``, the second the rest.

    Attributes:
        weights: One non-negative weight per vertex; at least one is positive.
        pure: The share of pure newcomers, from 0 to 1.
        main_low: Lower bound of the main share of a mixed newcomer, at least 0.5.
        main_high: Upper bound of that share, at most 1.
    """

    weights: tuple[float, ...]
    pure: float = 0.75
    main_low: float = 0.5
    main_high: float = 0.9

    def __post_init__(self) -> None:
        weights = np.asarray(self.weights, dtype=np.float64)
        if weights.ndim != 1 or weights.size == 0 or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("weights are non-negative numbers, at least one positive")
        if not 0 <= self.pure <= 1:
            raise ValueError("pure is a share from 0 to 1")
        if not 0.5 <= self.main_low <= self.main_high <= 1:
            raise ValueError("0.5 <= main_low <= main_high <= 1")
        if self.pure < 1 and np.count_nonzero(weights) < 2:
            raise ValueError("mixed newcomers need two vertices of positive weight")

    @classmethod
    def uniform(cls, n_vertices: int, pure: float = 0.75) -> "MembershipLaw":
        """Every vertex equally likely."""
        return cls(tuple([1.0] * n_vertices), pure)

    @classmethod
    def only(cls, vertex: int, n_vertices: int) -> "MembershipLaw":
        """Every newcomer pure, on one vertex."""
        weights = [0.0] * n_vertices
        weights[vertex] = 1.0
        return cls(tuple(weights), pure=1.0)

    @property
    def n_vertices(self) -> int:
        """The size of the simplex."""
        return len(self.weights)

    def draw(self, count: int, rng: np.random.Generator) -> FloatArray:
        """Shape (count, n_vertices): memberships, each row summing to 1."""
        weights = np.asarray(self.weights, dtype=np.float64)
        weights = weights / weights.sum()
        memberships: FloatArray = np.zeros((count, weights.size))
        if count == 0:
            return memberships
        main = rng.choice(weights.size, size=count, p=weights)
        is_pure = rng.random(count) < self.pure
        memberships[np.arange(count), main] = 1.0
        mixed = np.flatnonzero(~is_pure)
        if mixed.size:
            others = weights.copy()
            second = np.empty(mixed.size, dtype=np.int64)
            for position, row in enumerate(mixed):
                others_row = others.copy()
                others_row[main[row]] = 0.0
                second[position] = rng.choice(weights.size, p=others_row / others_row.sum())
            share = rng.uniform(self.main_low, self.main_high, size=mixed.size)
            memberships[mixed, main[mixed]] = share
            memberships[mixed, second] = 1.0 - share
        return memberships


@dataclass(frozen=True)
class Rate:
    """A piecewise-constant intensity: ``values[k]`` events per hour from ``times[k]`` on.

    Attributes:
        times: Increasing, the first one 0.
        values: Non-negative, one per time.
    """

    times: tuple[float, ...] = (0.0,)
    values: tuple[float, ...] = (0.0,)

    def __post_init__(self) -> None:
        if not self.times or len(self.times) != len(self.values):
            raise ValueError("a rate has one value per time, and at least one")
        if self.times[0] != 0 or any(
            b <= a for a, b in zip(self.times, self.times[1:], strict=False)
        ):
            raise ValueError("the times of a rate start at 0 and increase")
        if any(value < 0 for value in self.values):
            raise ValueError("a rate is non-negative")

    @classmethod
    def constant(cls, value: float) -> "Rate":
        """The same intensity at every time."""
        return cls((0.0,), (float(value),))

    def draw(self, horizon: float, rng: np.random.Generator) -> FloatArray:
        """The sorted event times of the Poisson process on (0, horizon]."""
        ends = (*self.times[1:], horizon)
        drawn = []
        for start, end, value in zip(self.times, ends, self.values, strict=True):
            stop = min(end, horizon)
            if stop <= start or value == 0:
                continue
            count = rng.poisson(value * (stop - start))
            drawn.append(rng.uniform(start, stop, size=count))
        times: FloatArray = np.sort(np.concatenate(drawn)) if drawn else np.zeros(0)
        return times


@dataclass(frozen=True)
class Cohort:
    """A group of newcomers who arrive together, uniformly between ``start`` and ``end``.

    Attributes:
        start: First arrival, in hours.
        end: Last arrival, in hours.
        count: How many arrive.
        law: The law of their memberships.
    """

    start: float
    end: float
    count: int
    law: MembershipLaw


@dataclass(frozen=True)
class RoleDrift:
    """A share of the pure members of one group moves to another group, block by block.

    Each chosen member switches its role on each block at a time drawn uniformly between
    ``start`` and ``end`` (or its arrival, if later): seen from the population, a ramp.

    Attributes:
        source: The group they leave.
        target: The group they join.
        share: The share of the pure members of ``source`` who move.
        start: Start of the ramp, in hours.
        end: End of the ramp, in hours.
    """

    source: int
    target: int
    share: float
    start: float
    end: float


FeedPolicy = Literal["uniform", "recent", "popular"]


@dataclass(frozen=True, kw_only=True)
class World:
    """Everything the simulator draws from.

    Attributes:
        tables: The tables of the true co-clusters through time; their shape is the true
            (Q, L), which an estimator may not share (scenarios S5 and S6).
        member_laws: ``(time, law)`` pairs: the law of the memberships of a member who
            arrives from that time on. The first time is 0.
        item_laws: The same for the propositions, over the blocks.
        initial_members: Members present at time 0.
        initial_items: Propositions open at time 0.
        member_rate: Arrivals of members per hour after time 0.
        item_rate: Openings of propositions per hour after time 0.
        cohorts: Extra arrivals of members (a burst is a cohort).
        item_lifetime: Mean lifetime of a proposition in hours, exponential; ``None``
            for propositions that never close.
        activity_mean: Mean number of sessions per hour of a member.
        activity_shape: Shape of the gamma law of the activity of members: small means a
            few very active members and many rare ones.
        session_size: Propositions the feed shows at each session.
        feed: ``"uniform"`` over the open propositions, ``"recent"`` weighted by
            ``exp(-age / feed_memory)``, or ``"popular"`` weighted by 1 + the votes received.
        feed_memory: Time scale of the ``"recent"`` feed, in hours.
        vote_delay: Mean delay between a proposition shown and the vote, exponential.
        drifts: Role drifts (scenario S1).
        sorted_arrivals: Members arrive grouped by their main group instead of at random
            (scenario S4).
    """

    tables: TableSchedule
    member_laws: tuple[tuple[float, MembershipLaw], ...]
    item_laws: tuple[tuple[float, MembershipLaw], ...]
    initial_members: int = 200
    initial_items: int = 20
    member_rate: Rate = field(default_factory=lambda: Rate.constant(2.0))
    item_rate: Rate = field(default_factory=lambda: Rate.constant(0.1))
    cohorts: tuple[Cohort, ...] = ()
    item_lifetime: float | None = None
    activity_mean: float = 0.05
    activity_shape: float = 0.5
    session_size: int = 5
    feed: FeedPolicy = "uniform"
    feed_memory: float = 48.0
    vote_delay: float = 0.5
    drifts: tuple[RoleDrift, ...] = ()
    sorted_arrivals: bool = False

    def __post_init__(self) -> None:
        n_groups, n_blocks = self.tables.shape
        for laws, size, kind in (
            (self.member_laws, n_groups, "member"),
            (self.item_laws, n_blocks, "item"),
        ):
            if not laws or laws[0][0] != 0:
                raise ValueError(f"the {kind} laws start at time 0")
            if any(law.n_vertices != size for _, law in laws):
                raise ValueError(f"every {kind} law has {size} vertices")
        for cohort in self.cohorts:
            if cohort.law.n_vertices != n_groups:
                raise ValueError(f"a cohort law has {n_groups} vertices")
        for drift in self.drifts:
            if not (0 <= drift.source < n_groups and 0 <= drift.target < n_groups):
                raise ValueError("a drift moves between groups of the world")
        if self.session_size < 1 or self.activity_mean <= 0 or self.activity_shape <= 0:
            raise ValueError("session_size, activity_mean and activity_shape are positive")
        if self.vote_delay < 0:
            raise ValueError("vote_delay is non-negative")

    @property
    def shape(self) -> tuple[int, int]:
        """The true (Q, L)."""
        return self.tables.shape

    @staticmethod
    def law_at(laws: Sequence[tuple[float, MembershipLaw]], time: float) -> int:
        """The index of the law in force at ``time``."""
        starts = np.asarray([start for start, _ in laws])
        return int(np.searchsorted(starts, time, "right") - 1)
