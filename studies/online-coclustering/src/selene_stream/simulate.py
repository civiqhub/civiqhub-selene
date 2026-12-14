# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The simulator: draw a stream of events from a world, and keep its truth apart.

The draw follows the mixed-membership model of the engine through time:

1. members arrive (Poisson process, cohorts), each with memberships ``theta[i]`` drawn from
   the law in force at its arrival, and draws at once its role ``z[i, l]`` on each block;
2. propositions open (Poisson process), each with memberships ``phi[j]`` over the blocks,
   and close after an exponential lifetime, if the world gives one;
3. each member opens sessions at its own rate ``a[i]`` (gamma across members); at each
   session the feed shows it ``session_size`` open propositions it has not seen yet;
4. a shown cell draws its block ``w[i, j]`` from ``phi[j]``; its co-cluster is
   ``(z[i, w], w)``; it carries a vote with the vote rate of that co-cluster at the time it
   is shown, after an exponential delay, at a level drawn from the tables in force at the
   time of the vote (with the role in force then, for a member whose role drifts).

The event log holds what a worker would see; :class:`Truth` holds everything else. Draws
come from independent streams spawned from one seed (members, propositions, sessions,
cells), so that a change in one part of a world leaves the draws of the others in place.
"""

from dataclasses import dataclass

import numpy as np

from civiqhub_selene.blocks._arrays import BoolArray, FloatArray, IntArray
from selene_stream.events import EventLog, Kind
from selene_stream.world import N_LEVELS, TableSchedule, World

__all__ = ["Truth", "simulate"]

_INFINITY = np.inf


def _draw_index(uniforms: FloatArray, laws: FloatArray) -> IntArray:
    """One index per row of ``laws``, by inverse cumulative sum of the row."""
    cumulative = np.cumsum(laws, axis=-1)[..., :-1]
    drawn: IntArray = (uniforms[..., np.newaxis] >= cumulative).sum(axis=-1).astype(np.int64)
    return drawn


@dataclass(frozen=True, eq=False)
class Truth:
    """What the simulator planted, which no estimator reads.

    Attributes:
        tables: The tables of the true co-clusters through time.
        member_time: Shape (M,): arrival of each member, in hours.
        member_memberships: Shape (M, Q): memberships at arrival.
        roles: Shape (M, L): the group each member follows on each block, at arrival.
        switch_time: Shape (M, L): when that role changes (``inf``: never).
        switch_group: Shape (M, L): the role after the change.
        drift_source, drift_target: Shape (M,): the groups a drifting member leaves and
            joins, -1 for a member that does not drift.
        activity: Shape (M,): sessions per hour.
        item_time: Shape (P,): opening of each proposition.
        item_close: Shape (P,): its closing (``inf``: never).
        item_memberships: Shape (P, L).
        cell_member, cell_item: Shape (C,): the shown cells, in order of showing.
        cell_time: Shape (C,): when each cell was shown.
        cell_block: Shape (C,): the block each shown cell drew.
    """

    tables: TableSchedule
    member_time: FloatArray
    member_memberships: FloatArray
    roles: IntArray
    switch_time: FloatArray
    switch_group: IntArray
    drift_source: IntArray
    drift_target: IntArray
    activity: FloatArray
    item_time: FloatArray
    item_close: FloatArray
    item_memberships: FloatArray
    cell_member: IntArray
    cell_item: IntArray
    cell_time: FloatArray
    cell_block: IntArray

    @property
    def shape(self) -> tuple[int, int]:
        """The true (Q, L)."""
        return self.tables.shape

    def roles_at(self, time: float) -> IntArray:
        """Shape (M, L): the roles in force at ``time``."""
        roles: IntArray = np.where(self.switch_time <= time, self.switch_group, self.roles)
        return roles

    def memberships_at(self, time: float) -> FloatArray:
        """Shape (M, Q): memberships at ``time``.

        A drifting member moves the mass of its source group to its target group in
        proportion to the blocks on which its role has switched.
        """
        memberships = self.member_memberships.copy()
        drifting = np.flatnonzero(self.drift_source >= 0)
        if drifting.size:
            switched = (self.switch_time[drifting] <= time).mean(axis=1)
            moved = memberships[drifting, self.drift_source[drifting]] * switched
            memberships[drifting, self.drift_source[drifting]] -= moved
            memberships[drifting, self.drift_target[drifting]] += moved
        return memberships

    def present_members(self, time: float) -> IntArray:
        """The members arrived at or before ``time``."""
        present: IntArray = np.flatnonzero(self.member_time <= time)
        return present

    def opened_items(self, time: float) -> IntArray:
        """The propositions opened at or before ``time``."""
        opened: IntArray = np.flatnonzero(self.item_time <= time)
        return opened


def _arrivals(
    world: World, horizon: float, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Arrival times and memberships of every member, sorted by time."""
    n_groups = world.shape[0]
    times = [np.zeros(world.initial_members), world.member_rate.draw(horizon, rng)]
    sources = [np.full(times[0].size, -1), np.full(times[1].size, -1)]
    for position, cohort in enumerate(world.cohorts):
        drawn = rng.uniform(cohort.start, cohort.end, size=cohort.count)
        times.append(drawn[drawn <= horizon])
        sources.append(np.full(times[-1].size, position))
    arrival = np.concatenate(times)
    source = np.concatenate(sources)
    order = np.argsort(arrival, kind="stable")
    arrival, source = arrival[order], source[order]
    memberships = np.zeros((arrival.size, n_groups))
    from_laws = np.flatnonzero(source < 0)
    law_index = np.array(
        [world.law_at(world.member_laws, t) for t in arrival[from_laws]], dtype=np.int64
    )
    for position, (_, law) in enumerate(world.member_laws):
        rows = from_laws[law_index == position]
        memberships[rows] = law.draw(rows.size, rng)
    for position, cohort in enumerate(world.cohorts):
        rows = np.flatnonzero(source == position)
        memberships[rows] = cohort.law.draw(rows.size, rng)
    if world.sorted_arrivals:
        memberships = memberships[np.argsort(memberships.argmax(axis=1), kind="stable")]
    return arrival, memberships


def _openings(
    world: World, horizon: float, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Opening times, closing times and memberships of every proposition."""
    opening = np.concatenate((np.zeros(world.initial_items), world.item_rate.draw(horizon, rng)))
    n_blocks = world.shape[1]
    memberships = np.zeros((opening.size, n_blocks))
    law_index = np.array([world.law_at(world.item_laws, t) for t in opening], dtype=np.int64)
    for position, (_, law) in enumerate(world.item_laws):
        rows = np.flatnonzero(law_index == position)
        memberships[rows] = law.draw(rows.size, rng)
    if world.item_lifetime is None:
        closing = np.full(opening.size, _INFINITY)
    else:
        closing = opening + rng.exponential(world.item_lifetime, size=opening.size)
    return opening, closing, memberships


def _drifts(
    world: World,
    arrival: FloatArray,
    memberships: FloatArray,
    roles: IntArray,
    rng: np.random.Generator,
) -> tuple[FloatArray, IntArray, IntArray, IntArray]:
    """Switch times and groups of the drifting roles."""
    n_members, n_blocks = roles.shape
    switch_time = np.full((n_members, n_blocks), _INFINITY)
    switch_group = roles.copy()
    source = np.full(n_members, -1, dtype=np.int64)
    target = np.full(n_members, -1, dtype=np.int64)
    for drift in world.drifts:
        candidates = np.flatnonzero(
            (memberships[:, drift.source] == 1.0) & (arrival < drift.end) & (source < 0)
        )
        chosen = candidates[rng.random(candidates.size) < drift.share]
        if chosen.size == 0:
            continue
        source[chosen] = drift.source
        target[chosen] = drift.target
        low = np.maximum(arrival[chosen], drift.start)[:, np.newaxis]
        times = low + (drift.end - low) * rng.random((chosen.size, n_blocks))
        on_source = roles[chosen] == drift.source
        switch_time[chosen] = np.where(on_source, times, _INFINITY)
        switch_group[chosen] = np.where(on_source, drift.target, roles[chosen])
    return switch_time, switch_group, source, target


def simulate(
    world: World, horizon: float, *, seed: int = 0, window: float = 1.0
) -> tuple[EventLog, Truth]:
    """Draw the events of ``world`` on ``[0, horizon]``.

    Args:
        world: What to draw from.
        horizon: Simulated hours.
        seed: Seed of every draw.
        window: Sessions are served by windows of this many hours; a proposition that
            opens inside a window is shown from the next one.

    Returns:
        The event log and the truth.
    """
    if horizon <= 0 or window <= 0:
        raise ValueError("horizon and window are positive")
    member_rng, item_rng, session_rng, cell_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(4)
    )
    n_blocks = world.shape[1]

    arrival, memberships = _arrivals(world, horizon, member_rng)
    n_members = arrival.size
    roles = _draw_index(member_rng.random((n_members, n_blocks)), memberships[:, np.newaxis, :])
    activity = member_rng.gamma(
        world.activity_shape, world.activity_mean / world.activity_shape, size=n_members
    )
    switch_time, switch_group, drift_source, drift_target = _drifts(
        world, arrival, memberships, roles, member_rng
    )
    opening, closing, item_memberships = _openings(world, horizon, item_rng)
    n_items = opening.size
    cumulative_items = np.cumsum(item_memberships, axis=1)[:, :-1]

    counts = session_rng.poisson(activity * (horizon - arrival))
    session_member = np.repeat(np.arange(n_members), counts)
    session_time = session_rng.uniform(arrival[session_member], horizon)
    order = np.argsort(session_time, kind="stable")
    session_member, session_time = session_member[order], session_time[order]

    laws = world.tables.state_probabilities()
    shown_keys = np.zeros(0, dtype=np.int64)
    received = np.zeros(n_items)
    cells_member, cells_item, cells_time, cells_block = [], [], [], []
    votes_member, votes_item, votes_time, votes_level = [], [], [], []
    edges = np.arange(0.0, horizon + window, window)
    cuts = np.searchsorted(session_time, edges, "left")
    for start, low, high in zip(edges[:-1], cuts[:-1], cuts[1:], strict=True):
        if high == low:
            continue
        is_open = (opening <= start) & (closing > start)
        open_items = np.flatnonzero(is_open)
        if open_items.size == 0:
            continue
        if world.feed == "uniform":
            weights = np.ones(open_items.size)
        elif world.feed == "recent":
            weights = np.exp(-(start - opening[open_items]) / world.feed_memory)
        else:
            weights = 1.0 + received[open_items]
        members = session_member[low:high]
        times = session_time[low:high]
        picks = open_items[
            cell_rng.choice(
                open_items.size, size=(members.size, world.session_size), p=weights / weights.sum()
            )
        ]
        member = np.repeat(members, world.session_size)
        when = np.repeat(times, world.session_size)
        item = picks.reshape(-1)
        keys = member * n_items + item
        _, first = np.unique(keys, return_index=True)
        first.sort()
        member, when, item, keys = member[first], when[first], item[first], keys[first]
        seen = np.zeros(keys.size, dtype=np.bool_)
        if shown_keys.size:
            position = np.searchsorted(shown_keys, keys)
            position = np.minimum(position, shown_keys.size - 1)
            seen = shown_keys[position] == keys
        fresh = ~seen & (when < closing[item])
        member, when, item, keys = member[fresh], when[fresh], item[fresh], keys[fresh]
        if keys.size == 0:
            continue
        shown_keys = np.union1d(shown_keys, keys)
        block = (cell_rng.random(keys.size)[:, np.newaxis] >= cumulative_items[item]).sum(axis=1)
        group = np.where(
            switch_time[member, block] <= when, switch_group[member, block], roles[member, block]
        )
        knot = world.tables.index_at(when)
        voting = cell_rng.random(keys.size) < 1.0 - laws[knot, group, block, 0]
        delay = (
            cell_rng.exponential(world.vote_delay, size=keys.size)
            if world.vote_delay > 0
            else np.zeros(keys.size)
        )
        vote_time = when + delay
        voting &= (vote_time <= horizon) & (vote_time < closing[item])
        cells_member.append(member)
        cells_item.append(item)
        cells_time.append(when)
        cells_block.append(block)
        if voting.any():
            v_member, v_item, v_time, v_block = (
                member[voting],
                item[voting],
                vote_time[voting],
                block[voting],
            )
            v_group = np.where(
                switch_time[v_member, v_block] <= v_time,
                switch_group[v_member, v_block],
                roles[v_member, v_block],
            )
            levels_law = laws[world.tables.index_at(v_time), v_group, v_block, 1:]
            levels_law = levels_law / levels_law.sum(axis=1, keepdims=True)
            level = 1 + _draw_index(cell_rng.random(v_member.size), levels_law)
            votes_member.append(v_member)
            votes_item.append(v_item)
            votes_time.append(v_time)
            votes_level.append(level)
            np.add.at(received, v_item, 1.0)

    def joined(parts: list[np.ndarray], dtype: type) -> np.ndarray:
        return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype=dtype)

    cell_member = joined(cells_member, np.int64)
    cell_item = joined(cells_item, np.int64)
    cell_time = joined(cells_time, np.float64)
    cell_block = joined(cells_block, np.int64)
    vote_member = joined(votes_member, np.int64)
    vote_item = joined(votes_item, np.int64)
    vote_time = joined(votes_time, np.float64)
    vote_level = joined(votes_level, np.int64)
    closes = np.flatnonzero(closing <= horizon)

    none_m = np.full(n_items, -1, dtype=np.int64)
    time = np.concatenate((arrival, opening, closing[closes], cell_time, vote_time))
    kind = np.concatenate(
        (
            np.full(n_members, Kind.JOIN),
            np.full(n_items, Kind.OPEN),
            np.full(closes.size, Kind.CLOSE),
            np.full(cell_time.size, Kind.SHOW),
            np.full(vote_time.size, Kind.VOTE),
        )
    ).astype(np.int64)
    member_column = np.concatenate(
        (np.arange(n_members), none_m, none_m[closes], cell_member, vote_member)
    )
    item_column = np.concatenate(
        (np.full(n_members, -1), np.arange(n_items), closes, cell_item, vote_item)
    )
    level_column = np.concatenate(
        (
            np.full(n_members + n_items + closes.size + cell_time.size, -1),
            vote_level,
        )
    )
    order = np.lexsort((kind, time))
    log = EventLog(
        time[order].astype(np.float64),
        kind[order],
        member_column[order].astype(np.int64),
        item_column[order].astype(np.int64),
        level_column[order].astype(np.int64),
        n_members,
        n_items,
        N_LEVELS,
        float(horizon),
    )
    for array in (memberships, item_memberships, roles):
        array.setflags(write=False)
    truth = Truth(
        world.tables,
        arrival,
        memberships,
        roles,
        switch_time,
        switch_group,
        drift_source,
        drift_target,
        activity,
        opening,
        closing,
        item_memberships,
        cell_member,
        cell_item,
        cell_time,
        cell_block,
    )
    return log, truth


def shown_mask(truth: Truth, members: IntArray, items: IntArray) -> BoolArray:
    """Shape (members, items): the cells of ``truth`` shown among these rows and columns."""
    row = np.full(truth.member_time.size, -1, dtype=np.int64)
    row[members] = np.arange(members.size)
    column = np.full(truth.item_time.size, -1, dtype=np.int64)
    column[items] = np.arange(items.size)
    mask = np.zeros((members.size, items.size), dtype=np.bool_)
    inside = (row[truth.cell_member] >= 0) & (column[truth.cell_item] >= 0)
    mask[row[truth.cell_member[inside]], column[truth.cell_item[inside]]] = True
    return mask
