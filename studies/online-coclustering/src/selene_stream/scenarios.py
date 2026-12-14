# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The scenarios of the study: one stationary world and six test inputs.

| Name | What changes | Input | In the model |
| --- | --- | --- | --- |
| S0 ``stationary`` | nothing: only the table grows | none | yes |
| S1 ``drift`` | a share of the members of one group moves to another | ramp | yes |
| S2 ``opinion_flip`` | one group changes its mind on one block | step | yes |
| S3 ``burst`` | a cohort of one group arrives within an hour | impulse | yes |
| S4 ``sorted_arrivals`` | members arrive grouped by group | adverse order | yes |
| S5 ``split`` | one group splits in two: the true Q grows by one | step | no |
| S6 ``new_theme`` | propositions of a new block open: the true L grows by one | step | no |

:func:`arrival_phase` is the world of prediction P7: members arrive only for a while, at
random or sorted by group (S4 with an end to the arrivals), so that the table stops growing
in members and every member is in before the end.

Each function returns a :class:`World` whose sizes and rates are those of :func:`base`,
unless overridden. The estimator is always run at the shape of ``stationary``; in S5 and
S6 the world has one more group or block than the estimator.
"""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from selene_stream.world import (
    Cohort,
    MembershipLaw,
    Rate,
    RoleDrift,
    Tables,
    TableSchedule,
    World,
)

__all__ = [
    "SCENARIOS",
    "arrival_phase",
    "base",
    "burst",
    "drift",
    "new_theme",
    "opinion_flip",
    "sorted_arrivals",
    "split",
    "stationary",
]

DEFAULT_SHAPE = (3, 3)
"""(Q, L) of every scenario: three groups and three blocks, 27 profiles."""

HORIZON = 336.0
"""Two weeks, in hours."""

_TABLES_SEED = 1


def _tables(n_groups: int, n_blocks: int) -> Tables:
    return Tables.separated(n_groups, n_blocks, seed=_TABLES_SEED)


def base(
    n_groups: int = DEFAULT_SHAPE[0], n_blocks: int = DEFAULT_SHAPE[1], **settings: Any
) -> World:
    """The world every scenario starts from: uniform laws, three quarters of pure members.

    ``settings`` override any field of :class:`World`.
    """
    world = World(
        tables=TableSchedule.constant(_tables(n_groups, n_blocks)),
        member_laws=((0.0, MembershipLaw.uniform(n_groups, pure=0.75)),),
        item_laws=((0.0, MembershipLaw.uniform(n_blocks, pure=0.8)),),
    )
    return replace(world, **settings)


def stationary(**settings: Any) -> World:
    """S0: nothing changes but the size of the table."""
    return base(**settings)


def drift(
    *, share: float = 0.5, start: float = 112.0, end: float = 224.0, **settings: Any
) -> World:
    """S1: half of the pure members of group 0 move to group 1, between ``start`` and ``end``.

    The speed of the drift is ``share / (end - start)`` of the group per hour.
    """
    return replace(base(**settings), drifts=(RoleDrift(0, 1, share, start, end),))


def opinion_flip(*, at: float = 168.0, group: int = 0, block: int = 0, **settings: Any) -> World:
    """S2: at ``at``, the latent mean of ``(group, block)`` jumps to its mirror, 6 - mean.

    When that mean is neutral (3), it jumps to 4.6 instead.
    """
    world = base(**settings)
    before = world.tables.tables[0]
    mean = float(before.latent_mean[group, block])
    after = before.with_mean(group, block, 4.6 if abs(mean - 3.0) < 1e-9 else 6.0 - mean)
    return replace(world, tables=TableSchedule.step(before, after, at))


def burst(
    *, at: float = 168.0, count: int = 500, group: int = 2, duration: float = 1.0, **settings: Any
) -> World:
    """S3: ``count`` pure members of ``group`` arrive within ``duration`` hours from ``at``."""
    world = base(**settings)
    n_groups = world.shape[0]
    cohort = Cohort(at, at + duration, count, MembershipLaw.only(group, n_groups))
    return replace(world, cohorts=(cohort,))


def sorted_arrivals(**settings: Any) -> World:
    """S4: the same members as S0, arriving grouped by their main group."""
    return replace(base(**settings), sorted_arrivals=True)


def arrival_phase(
    *,
    sorted_order: bool,
    initial_members: int = 60,
    rate: float = 4.0,
    until: float = 120.0,
    **settings: Any,
) -> World:
    """P7: ``initial_members`` at time 0, then ``rate`` arrivals per hour until ``until``.

    With ``sorted_order`` the members arrive grouped by their main group (as in S4);
    otherwise in a random order. Both draw the same memberships from the same law.
    """
    return replace(
        base(**settings),
        initial_members=initial_members,
        member_rate=Rate((0.0, until), (rate, 0.0)),
        sorted_arrivals=sorted_order,
    )


def split(*, at: float = 168.0, group: int = 0, block: int = 1, **settings: Any) -> World:
    """S5: group ``group`` is two groups that vote alike until ``at``, then differ on ``block``.

    The world has Q + 1 groups: the last one is the hidden half of ``group``. Before ``at``
    its tables copy those of ``group``; from ``at`` on, its latent mean on ``block`` is the
    mirror of that of ``group``.
    """
    world = base(**settings)
    tables = world.tables.tables[0]
    n_groups = tables.shape[0]
    rows = [*range(n_groups), group]
    copied = Tables(tables.vote_rate[rows], tables.latent_mean[rows], tables.latent_spread[rows])
    mean = float(tables.latent_mean[group, block])
    after = copied.with_mean(n_groups, block, 4.6 if abs(mean - 3.0) < 1e-9 else 6.0 - mean)
    weights = [1.0] * n_groups + [0.5]
    weights[group] = 0.5
    law = MembershipLaw(tuple(weights), pure=0.75)
    return replace(
        world,
        tables=TableSchedule.step(copied, after, at),
        member_laws=((0.0, law),),
    )


def new_theme(*, at: float = 168.0, share: float = 0.7, **settings: Any) -> World:
    """S6: from ``at`` on, a share of the new propositions belongs to a new block.

    The world has L + 1 blocks. Before ``at``, no proposition belongs to the last one;
    from ``at`` on, ``share`` of the new propositions are pure members of it.
    """
    world = base(**settings)
    tables = world.tables.tables[0]
    n_groups, n_blocks = tables.shape
    wider = Tables.separated(n_groups, n_blocks + 1, seed=_TABLES_SEED)
    columns = Tables(
        [[*tables.vote_rate[q], wider.vote_rate[q, -1]] for q in range(n_groups)],
        [[*tables.latent_mean[q], wider.latent_mean[q, -1]] for q in range(n_groups)],
        [[*tables.latent_spread[q], wider.latent_spread[q, -1]] for q in range(n_groups)],
    )
    before = MembershipLaw((*([1.0] * n_blocks), 0.0), pure=0.8)
    after = MembershipLaw((*([(1 - share) / n_blocks] * n_blocks), share), pure=0.8)
    return replace(
        world,
        tables=TableSchedule.constant(columns),
        member_laws=world.member_laws,
        item_laws=((0.0, before), (at, after)),
    )


SCENARIOS: dict[str, Callable[..., World]] = {
    "S0": stationary,
    "S1": drift,
    "S2": opinion_flip,
    "S3": burst,
    "S4": sorted_arrivals,
    "S5": split,
    "S6": new_theme,
}
"""Every scenario by its code."""
