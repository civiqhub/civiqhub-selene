# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Online estimation of the mixed-membership model: the state of one Project, batch by batch.

This is Algorithm 3 of the internal note "Sampling the roles instead of enumerating them"
(SAEM-Gibbs, November 2026), ported from its companion notebook onto the pieces of the
engine: the tables ``F`` and the update of the response model come from
``civiqhub_selene.blocks.responses.OrdinalProbit``, unchanged.

The state holds, per member ``i``: its memberships ``theta[i]``, its roles ``z[i, l]``, the
block ``w`` of each of its shown cells, a running statistic ``s_theta[i]`` and its number of
visits ``n_i`` since its last event. Shared: the tables ``S_phi`` (P, L) and ``S_n``
(Q, L, K + 1), sums of one contribution per member, and the parameters ``phi`` and those
of the response model. A batch of events:

1. withdraws the contribution of the members it touches (``recomputed`` only; with
   ``stored`` contributions the first sweep of a visit replaces it);
2. applies the events: new members at uniform memberships, new propositions at uniform
   memberships, new cells, new votes;
3. visits each touched member: its count of visits restarts, then ``sweeps_per_visit``
   sweeps of Gibbs (G1)-(G2), each followed by a step ``1 / n_i`` on its statistics and
   the local M step of ``theta[i]``;
4. refreshes the shared parameters from ``S_phi`` and ``S_n``;
5. every ``pass_every`` batches, sweeps every member once, then refreshes.

Two E steps are available. ``estep="sampled"`` is the sweep of the note: (G1) a block for
each cell given the roles, (G2) a role for each block given the blocks, with the
Rao-Blackwell statistics of the note. ``estep="exact"`` replaces the sweep by the exact
posterior of the member over its ``Q ** L`` profiles: with ``stored`` contributions this is
the incremental EM of Neal and Hinton (1998), whose free energy never decreases on a fixed
table; it is the reference of the study.

Nothing here reads the truth. Members and propositions are the integers of the event log.
"""

from dataclasses import dataclass
from itertools import chain
from typing import Any, Literal

import numpy as np

from civiqhub_selene.blocks._arrays import BoolArray, FloatArray, IntArray
from civiqhub_selene.blocks.responses import OrdinalProbit, OrdinalProbitParameters
from selene_stream.events import Batch, Kind, Snapshot
from selene_stream.responses import response_model
from selene_stream.world import N_LEVELS

__all__ = ["OnlineMixedMembership", "Settings", "Start", "profiles", "step_size"]

_TINY = 1e-300
_STATES = N_LEVELS + 1


def profiles(n_groups: int, n_blocks: int) -> IntArray:
    """Shape (Q ** L, L): every profile, the group followed on each block, in product order."""
    grids = np.meshgrid(*[np.arange(n_groups)] * n_blocks, indexing="ij")
    table: IntArray = np.stack([grid.reshape(-1) for grid in grids], axis=1).astype(np.int64)
    return table


def step_size(t: int, burn_in: int, exponent: float = 1.0) -> float:
    """The step of eq. (17) of the note: 1 for ``t <= burn_in``, then ``(t - burn_in) ** -a``."""
    return 1.0 if t <= burn_in else float(t - burn_in) ** (-exponent)


def _normalised(weights: FloatArray) -> FloatArray:
    totals = weights.sum(axis=-1, keepdims=True)
    uniform = np.full_like(weights, 1.0 / weights.shape[-1])
    rows: FloatArray = np.divide(weights, totals, out=uniform, where=totals > 0)
    return rows


def _draw(uniforms: FloatArray, weights: FloatArray) -> IntArray:
    """One index per row of non-negative ``weights`` (not normalised)."""
    cumulative = np.cumsum(weights, axis=-1)
    scaled = uniforms * cumulative[..., -1]
    drawn: IntArray = (scaled[..., np.newaxis] >= cumulative[..., :-1]).sum(axis=-1)
    return drawn.astype(np.int64)


@dataclass(frozen=True, kw_only=True)
class Settings:
    """The settings of an online run.

    Attributes:
        n_groups: Q.
        n_blocks: L.
        voter_concentration: alpha, the Dirichlet pseudo-count on ``theta``, as in the
            engine (default 1.2).
        item_concentration: beta, on ``phi`` (default 1).
        estep: ``"sampled"`` (Gibbs sweeps) or ``"exact"`` (enumeration of the profiles).
        contributions: ``"stored"`` (Rao-Blackwell averages kept per member and per cell)
            or ``"recomputed"`` (counts read on the current roles and blocks; sampled only).
        sweeps_per_visit: n_v.
        refresh_every: Batches between two refreshes of the shared parameters.
        pass_every: Batches between two sweeps of every member (R); ``None`` for none.
        step_floor: Floor of the step ``1 / n_i`` of a member (gamma_min); 0 for none.
        gain: ``"visits"``: a member averages its statistics with the step ``1 / n_i``
            (Algorithm 3); ``"replace"``: its new statistics replace the old ones (step 1),
            which with the exact E step is the incremental EM. Defaults to ``"replace"``
            for the exact E step and to ``"visits"`` for the sampled one.
        response: ``"engine"``: the engine's ordinal probit, whose M step is generalised
            (a few inner steps); ``"exact"``: the same model with an exact M step
            (:mod:`selene_stream.responses`).
    """

    n_groups: int
    n_blocks: int
    voter_concentration: float = 1.2
    item_concentration: float = 1.0
    estep: Literal["sampled", "exact"] = "sampled"
    contributions: Literal["stored", "recomputed"] = "stored"
    sweeps_per_visit: int = 3
    refresh_every: int = 1
    pass_every: int | None = 10
    step_floor: float = 0.0
    gain: Literal["visits", "replace"] | None = None
    response: Literal["engine", "exact"] = "engine"

    def __post_init__(self) -> None:
        if self.gain is None:
            object.__setattr__(self, "gain", "replace" if self.estep == "exact" else "visits")
        if self.n_groups < 1 or self.n_blocks < 1:
            raise ValueError("n_groups and n_blocks are positive")
        if self.estep == "exact" and self.contributions != "stored":
            raise ValueError("the exact E step keeps stored contributions")
        if self.estep == "exact" and self.n_groups**self.n_blocks > 4096:
            raise ValueError("the exact E step enumerates at most 4096 profiles")
        if self.sweeps_per_visit < 1 or self.refresh_every < 1:
            raise ValueError("sweeps_per_visit and refresh_every are at least 1")
        if not 0 <= self.step_floor <= 1:
            raise ValueError("step_floor is from 0 to 1")


@dataclass(frozen=True, eq=False)
class Start:
    """Parameters to start from, on the members and propositions of a snapshot.

    Attributes:
        voter_memberships: Shape (members, Q), in the order of the snapshot.
        item_memberships: Shape (items, L), in the order of the snapshot.
        response: Parameters of the response model.
    """

    voter_memberships: FloatArray
    item_memberships: FloatArray
    response: OrdinalProbitParameters


class _Grow:
    """A NumPy array whose first axis grows by doubling."""

    def __init__(self, shape: tuple[int, ...], dtype: type, fill: float = 0) -> None:
        self.fill = fill
        self.data: np.ndarray[Any, Any] = np.full(
            (max(shape[0], 16), *shape[1:]), fill, dtype=dtype
        )

    def ensure(self, size: int) -> None:
        if size > self.data.shape[0]:
            capacity = max(size, 2 * self.data.shape[0])
            grown = np.full((capacity, *self.data.shape[1:]), self.fill, dtype=self.data.dtype)
            grown[: self.data.shape[0]] = self.data
            self.data = grown


class OnlineMixedMembership:
    """The state of one Project and the moves of Algorithm 3. See the module docstring.

    Args:
        settings: The settings of the run.
        seed: Seed of the draws of the sweeps.
    """

    def __init__(self, settings: Settings, *, seed: int = 0) -> None:
        self.settings = settings
        self.rng = np.random.default_rng(seed)
        self.response_model = response_model(settings.response)
        n_groups, n_blocks = settings.n_groups, settings.n_blocks
        self.profiles = profiles(n_groups, n_blocks) if settings.estep == "exact" else None
        stored = settings.contributions == "stored"
        # Members.
        self.n_members = 0
        self.theta = _Grow((16, n_groups), np.float64, 1.0 / n_groups)
        self.s_theta = _Grow((16, n_groups), np.float64)
        self.visits = _Grow((16,), np.int64)
        self.roles = _Grow((16, n_blocks), np.int64)
        self.present = _Grow((16,), np.bool_, False)
        self.s_n = _Grow((16, n_groups, n_blocks, _STATES), np.float64) if stored else None
        self.included = _Grow((16,), np.bool_, False)
        n_profiles = len(self.profiles) if self.profiles is not None else 1
        self.posterior = _Grow((16, n_profiles), np.float64, 1.0 / n_profiles)
        self.entropy = _Grow((16,), np.float64)
        self.member_cells: list[list[int]] = []
        # Propositions.
        self.n_items = 0
        self.phi = _Grow((16, n_blocks), np.float64, 1.0 / n_blocks)
        self.s_phi = _Grow((16, n_blocks), np.float64)
        self.c_phi = _Grow((16, n_blocks), np.float64)
        self.opened = _Grow((16,), np.bool_, False)
        # Cells.
        self.n_cells = 0
        self.cell_member = _Grow((16,), np.int64, -1)
        self.cell_item = _Grow((16,), np.int64, -1)
        self.cell_state = _Grow((16,), np.int64)
        self.cell_block = _Grow((16,), np.int64)
        self.s_nu = _Grow((16, n_blocks), np.float64) if stored else None
        # Exact E step only: the joint posterior of (role on the block, block) of each cell,
        # which lets a new vote on a stored cell move its mass to its new state.
        exact = settings.estep == "exact"
        self.s_joint = _Grow((16, n_groups, n_blocks), np.float64) if exact else None
        self.cell_stored = _Grow((16,), np.bool_, False)
        self._joint: FloatArray = np.zeros((0, n_groups, n_blocks))
        self.cell_index: dict[int, int] = {}
        # Shared.
        self.s_counts = np.zeros((n_groups, n_blocks, _STATES))
        self.c_counts = np.zeros((n_groups, n_blocks, _STATES))
        self.response: OrdinalProbitParameters | None = None
        self.law = np.zeros((n_groups, n_blocks, _STATES))
        self.log_law = np.zeros((n_groups, n_blocks, _STATES))
        # Bookkeeping.
        self.free_energy_after_events = float("nan")
        self.batches = 0
        self.operations = 0
        self.event_operations = 0
        self.pass_operations = 0

    # Sizes and views ---------------------------------------------------------------------

    def _ensure(self, n_members: int, n_items: int) -> None:
        for array in (self.theta, self.s_theta, self.visits, self.roles, self.present):
            array.ensure(n_members)
        self.included.ensure(n_members)
        self.posterior.ensure(n_members)
        self.entropy.ensure(n_members)
        while len(self.member_cells) < n_members:
            self.member_cells.append([])
        if self.s_n is not None:
            self.s_n.ensure(n_members)
        for array in (self.phi, self.s_phi, self.c_phi, self.opened):
            array.ensure(n_items)
        self.n_members = max(self.n_members, n_members)
        self.n_items = max(self.n_items, n_items)

    @property
    def voter_memberships(self) -> FloatArray:
        """Shape (members seen, Q): ``theta``."""
        theta: FloatArray = self.theta.data[: self.n_members]
        return theta

    @property
    def item_memberships(self) -> FloatArray:
        """Shape (propositions seen, L): ``phi``."""
        phi: FloatArray = self.phi.data[: self.n_items]
        return phi

    @property
    def present_members(self) -> IntArray:
        """The members that joined."""
        present: IntArray = np.flatnonzero(self.present.data[: self.n_members])
        return present

    @property
    def opened_items(self) -> IntArray:
        """The propositions that opened."""
        opened: IntArray = np.flatnonzero(self.opened.data[: self.n_items])
        return opened

    def state_bytes(self) -> int:
        """Bytes the state keeps beyond the votes themselves (roles, blocks, statistics)."""
        m, p, c = self.n_members, self.n_items, self.n_cells
        own = (
            self.theta.data[:m].nbytes
            + self.s_theta.data[:m].nbytes
            + self.roles.data[:m].nbytes
            + self.cell_block.data[:c].nbytes
            + self.phi.data[:p].nbytes
            + self.s_phi.data[:p].nbytes
        )
        if self.s_n is not None and self.s_nu is not None:
            own += self.s_n.data[:m].nbytes + self.s_nu.data[:c].nbytes
        return int(own)

    # Events ------------------------------------------------------------------------------

    def _join(self, members: IntArray) -> None:
        if members.size == 0:
            return
        self._ensure(int(np.max(members)) + 1, self.n_items)
        n_groups = self.settings.n_groups
        self.present.data[members] = True
        self.theta.data[members] = 1.0 / n_groups
        self.s_theta.data[members] = 0.0
        self.visits.data[members] = 0
        self.roles.data[members] = self.rng.integers(
            0, n_groups, size=(members.size, self.settings.n_blocks)
        )

    def _open(self, items: IntArray) -> None:
        if items.size == 0:
            return
        self._ensure(self.n_members, int(np.max(items)) + 1)
        self.opened.data[items] = True
        self.phi.data[items] = 1.0 / self.settings.n_blocks
        self.s_phi.data[items] = 0.0

    def _show(self, members: IntArray, items: IntArray) -> None:
        count = members.size
        if count == 0:
            return
        start, stop = self.n_cells, self.n_cells + count
        for array in (self.cell_member, self.cell_item, self.cell_state, self.cell_block):
            array.ensure(stop)
        if self.s_nu is not None:
            self.s_nu.ensure(stop)
            self.s_nu.data[start:stop] = 0.0
        if self.s_joint is not None:
            self.s_joint.ensure(stop)
            self.s_joint.data[start:stop] = 0.0
        self.cell_stored.ensure(stop)
        self.cell_stored.data[start:stop] = False
        self.cell_member.data[start:stop] = members
        self.cell_item.data[start:stop] = items
        self.cell_state.data[start:stop] = 0
        self.cell_block.data[start:stop] = self.rng.integers(0, self.settings.n_blocks, size=count)
        keys = (members * (1 << 32) + items).tolist()
        self.cell_index.update(zip(keys, range(start, stop), strict=True))
        for member, cell in zip(members.tolist(), range(start, stop), strict=True):
            self.member_cells[member].append(cell)
        self.n_cells = stop

    def _vote(self, members: IntArray, items: IntArray, levels: IntArray) -> None:
        if members.size == 0:
            return
        keys = (members * (1 << 32) + items).tolist()
        positions = np.fromiter((self.cell_index[key] for key in keys), dtype=np.int64)
        self.cell_state.data[positions] = levels

    def _cells_of(self, rows: IntArray) -> IntArray:
        """The cells of the members ``rows``, in increasing order."""
        if 8 * rows.size > self.n_members:
            cells: IntArray = np.flatnonzero(np.isin(self.cell_member.data[: self.n_cells], rows))
            return cells
        lists = [self.member_cells[row] for row in rows.tolist()]
        gathered = np.fromiter(chain.from_iterable(lists), dtype=np.int64)
        gathered.sort()
        return gathered

    # Contributions read on the current roles and blocks ("recomputed") -------------------

    def _counts(self, rows: IntArray) -> tuple[FloatArray, FloatArray]:
        cells = self._cells_of(rows)
        n_groups, n_blocks = self.settings.n_groups, self.settings.n_blocks
        item = self.cell_item.data[cells]
        block = self.cell_block.data[cells]
        group = self.roles.data[self.cell_member.data[cells], block]
        state = self.cell_state.data[cells]
        c_phi = np.bincount(
            item * n_blocks + block, minlength=self.phi.data.shape[0] * n_blocks
        ).reshape(-1, n_blocks)
        c_n = np.bincount(
            (group * n_blocks + block) * _STATES + state, minlength=n_groups * n_blocks * _STATES
        ).reshape(n_groups, n_blocks, _STATES)
        return c_phi.astype(np.float64), c_n.astype(np.float64)

    def _withdraw(self, rows: IntArray) -> None:
        if self.settings.contributions != "recomputed":
            return
        rows = rows[self.included.data[rows]]
        if rows.size == 0:
            return
        c_phi, c_n = self._counts(rows)
        self.c_phi.data[: c_phi.shape[0]] -= c_phi
        self.c_counts -= c_n
        self.included.data[rows] = False

    def _include(self, rows: IntArray) -> None:
        if self.settings.contributions != "recomputed":
            return
        c_phi, c_n = self._counts(rows)
        self.c_phi.data[: c_phi.shape[0]] += c_phi
        self.c_counts += c_n
        self.included.data[rows] = True

    # The E steps -------------------------------------------------------------------------

    def _sweep(
        self, rows: IntArray
    ) -> tuple[IntArray, IntArray, FloatArray, FloatArray, FloatArray]:
        """One sweep (G1)-(G2) of the members ``rows`` (sorted, distinct).

        Returns the cells, their member as a position in ``rows``, the block
        responsibilities ``nu`` (cells, L), the role statistic (rows, Q) and the
        co-cluster counts (rows, Q, L, K + 1) of eq. (12) of the note.
        """
        n_groups, n_blocks = self.settings.n_groups, self.settings.n_blocks
        cells = self._cells_of(rows)
        local = np.searchsorted(rows, self.cell_member.data[cells])
        item = self.cell_item.data[cells]
        state = self.cell_state.data[cells]
        roles = self.roles.data[rows]
        cell_roles = roles[local]
        blocks = np.arange(n_blocks)
        # (G1): a block for each cell, given the roles of its member.
        weights = self.phi.data[item] * self.law[cell_roles, blocks, state[:, np.newaxis]]
        totals = weights.sum(axis=1)
        nu = weights / np.where(totals > 0, totals, 1.0)[:, np.newaxis]
        drawn = _draw(self.rng.random(cells.size), weights)
        self.cell_block.data[cells] = drawn
        # Counts of the members on the roles before (G2), as the note does.
        flat = (
            (local[:, np.newaxis] * n_groups + cell_roles) * n_blocks + blocks
        ) * _STATES + state[:, np.newaxis]
        counts = np.bincount(
            flat.reshape(-1),
            weights=nu.reshape(-1),
            minlength=rows.size * n_groups * n_blocks * _STATES,
        ).reshape(rows.size, n_groups, n_blocks, _STATES)
        # (G2): a role for each block, read on the cells that drew it.
        own = np.bincount(
            (local * n_blocks + drawn) * _STATES + state, minlength=rows.size * n_blocks * _STATES
        ).reshape(rows.size, n_blocks, _STATES)
        log_theta = np.log(np.maximum(self.theta.data[rows], _TINY))
        scores = log_theta[:, np.newaxis, :] + np.einsum("mlk,qlk->mlq", own, self.log_law)
        zeta = np.exp(scores - scores.max(axis=-1, keepdims=True))
        zeta /= zeta.sum(axis=-1, keepdims=True)
        self.roles.data[rows] = _draw(self.rng.random((rows.size, n_blocks)), zeta)
        cost = cells.size * (n_groups + n_blocks)
        self.operations += cost
        role_statistic: FloatArray = zeta.sum(axis=1)
        return cells, local, nu, role_statistic, counts

    def _exact(
        self, rows: IntArray
    ) -> tuple[IntArray, IntArray, FloatArray, FloatArray, FloatArray]:
        """The exact posterior of the members ``rows`` over their profiles.

        Same returns as :meth:`_sweep`; it also keeps the posterior of each member, which
        the free energy reads.
        """
        assert self.profiles is not None
        n_groups, n_blocks = self.settings.n_groups, self.settings.n_blocks
        table = self.profiles
        n_profiles = table.shape[0]
        cells = self._cells_of(rows)
        local = np.searchsorted(rows, self.cell_member.data[cells])
        item = self.cell_item.data[cells]
        state = self.cell_state.data[cells]
        blocks = np.arange(n_blocks)
        by_profile = self.law[table, blocks]  # (C, L, S)
        terms = self.phi.data[item][:, np.newaxis, :] * np.moveaxis(by_profile[:, :, state], 2, 0)
        cell_probability = terms.sum(axis=2)  # (cells, C)
        log_theta = np.log(np.maximum(self.theta.data[rows], _TINY))
        scores = log_theta[:, table].sum(axis=2) if n_blocks else np.zeros((rows.size, n_profiles))
        logs = np.log(np.maximum(cell_probability, _TINY))
        np.add.at(scores, local, logs)
        posterior = np.exp(scores - scores.max(axis=1, keepdims=True))
        posterior /= posterior.sum(axis=1, keepdims=True)
        self.posterior.data[rows] = posterior
        # Responsibility of each (cell, profile, block), then by role.
        share = terms / np.maximum(cell_probability, _TINY)[:, :, np.newaxis]
        weighted = share * posterior[local][:, :, np.newaxis]  # (cells, C, L)
        # Entropy of the joint posterior of (roles, blocks): profiles, then blocks given them.
        cell_entropy = -(share * np.log(np.maximum(share, _TINY))).sum(axis=2)  # (cells, C)
        blocks_entropy = np.bincount(
            local, weights=(posterior[local] * cell_entropy).sum(axis=1), minlength=rows.size
        )
        profile_entropy = -(posterior * np.log(np.maximum(posterior, _TINY))).sum(axis=1)
        self.entropy.data[rows] = profile_entropy + blocks_entropy
        nu = weighted.sum(axis=1)
        follows = np.zeros((n_profiles, n_blocks, n_groups))
        follows[np.arange(n_profiles)[:, np.newaxis], blocks, table] = 1.0
        by_role = np.einsum("ncl,clq->nlq", weighted, follows)  # (cells, L, Q)
        flat = (
            (local[:, np.newaxis, np.newaxis] * n_groups + np.arange(n_groups)) * n_blocks
            + blocks[:, np.newaxis]
        ) * _STATES + state[:, np.newaxis, np.newaxis]
        counts = np.bincount(
            flat.reshape(-1),
            weights=by_role.reshape(-1),
            minlength=rows.size * n_groups * n_blocks * _STATES,
        ).reshape(rows.size, n_groups, n_blocks, _STATES)
        role_statistic: FloatArray = np.einsum("mc,clq->mq", posterior, follows)
        roles_now = np.einsum("mc,clq->mlq", posterior, follows).argmax(axis=2)
        self.roles.data[rows] = roles_now
        self.operations += 2 * cells.size * n_blocks * n_profiles
        self._joint = np.moveaxis(by_role, 2, 1)  # (cells, Q, L), read by visit
        return cells, local, nu, role_statistic, counts

    # The free energy across a batch --------------------------------------------------------

    def _follows(self) -> FloatArray:
        assert self.profiles is not None
        n_profiles, n_blocks = self.profiles.shape
        follows = np.zeros((n_profiles, n_blocks, self.settings.n_groups))
        follows[np.arange(n_profiles)[:, np.newaxis], np.arange(n_blocks), self.profiles] = 1.0
        return follows

    def _revote(self, cells: IntArray, before: IntArray) -> None:
        """A stored cell got a vote: its stored joint moves from the old state to the new one.

        The posterior ``q`` is left as it was, which is still a valid distribution of the
        latent variables: the free energy then reads the new data at the old ``q``.
        """
        if cells.size == 0 or self.s_joint is None or self.s_n is None:
            return
        member = self.cell_member.data[cells]
        after = self.cell_state.data[cells]
        joint = self.s_joint.data[cells]
        np.subtract.at(self.s_n.data, (member, slice(None), slice(None), before), joint)
        np.add.at(self.s_n.data, (member, slice(None), slice(None), after), joint)
        for state, sign in ((before, -1.0), (after, 1.0)):
            for position in range(cells.size):
                self.s_counts[:, :, state[position]] += sign * joint[position]

    def _extend(self, rows: IntArray) -> None:
        """Extend the stored posterior of the members ``rows`` to their cells not yet stored,
        and bring into the free energy every present member it does not count yet.

        The posterior of the profiles stays as the last visit left it (the prior of the
        memberships for a member never visited); each new cell takes the law of its block
        given the profile at the current parameters. This is a valid ``q``: the free energy
        then measures what the new data change before the algorithm moves.
        """
        if self.s_joint is None or self.s_n is None or self.s_nu is None:
            return
        assert self.profiles is not None
        table = self.profiles
        n_blocks = self.settings.n_blocks
        follows = self._follows()
        # A member who joined without a cell enters the free energy now, with the events:
        # left out, it would enter at the first pass that visits it, and its prior term,
        # (alpha - 1) sum_q log theta_iq, would be counted as a move of the algorithm.
        n_members = self.n_members
        waiting = np.flatnonzero(self.present.data[:n_members] & ~self.included.data[:n_members])
        rows = np.union1d(np.asarray(rows, dtype=np.int64), waiting)
        fresh = rows[~self.included.data[rows]]
        if fresh.size:
            log_theta = np.log(np.maximum(self.theta.data[fresh], _TINY))
            prior = np.exp(log_theta[:, table].sum(axis=2))
            prior /= prior.sum(axis=1, keepdims=True)
            self.posterior.data[fresh] = prior
            self.s_theta.data[fresh] = np.einsum("mc,clq->mq", prior, follows)
            self.entropy.data[fresh] = -(prior * np.log(np.maximum(prior, _TINY))).sum(axis=1)
            self.s_n.data[fresh] = 0.0
            self.included.data[fresh] = True
        cells = self._cells_of(rows)
        cells = cells[~self.cell_stored.data[cells]]
        if cells.size == 0:
            return
        local = np.searchsorted(rows, self.cell_member.data[cells])
        item = self.cell_item.data[cells]
        state = self.cell_state.data[cells]
        blocks = np.arange(n_blocks)
        terms = self.phi.data[item][:, np.newaxis, :] * np.moveaxis(
            self.law[table, blocks][:, :, state], 2, 0
        )
        share = terms / np.maximum(terms.sum(axis=2), _TINY)[:, :, np.newaxis]
        posterior = self.posterior.data[rows][local]
        weighted = share * posterior[:, :, np.newaxis]
        joint = np.einsum("ncl,clq->nql", weighted, follows)
        nu = joint.sum(axis=1)
        self.s_nu.data[cells] = nu
        self.s_joint.data[cells] = joint
        np.add.at(self.s_phi.data, (item[:, np.newaxis], blocks), nu)
        member = self.cell_member.data[cells]
        for position in range(cells.size):
            self.s_n.data[member[position], :, :, state[position]] += joint[position]
            self.s_counts[:, :, state[position]] += joint[position]
        cell_entropy = -(share * np.log(np.maximum(share, _TINY))).sum(axis=2)
        self.entropy.data[rows] += np.bincount(
            local, weights=(posterior * cell_entropy).sum(axis=1), minlength=rows.size
        )
        self.cell_stored.data[cells] = True

    # The three moves ---------------------------------------------------------------------

    def visit(
        self,
        rows: IntArray,
        *,
        sweeps: int | None = None,
        restart: bool = False,
        step: float | None = None,
    ) -> None:
        """Visit the members ``rows``: E steps, running averages, local M step.

        Args:
            rows: Members, distinct.
            sweeps: E steps per member; defaults to ``sweeps_per_visit`` (1 for the exact E
                step, which needs no more).
            restart: Set the count of visits of each member to zero first: its cells have
                changed, its past average is stale.
            step: A step shared by every member in place of ``1 / n_i`` (batch fits).
        """
        rows = np.unique(np.asarray(rows, dtype=np.int64))
        if rows.size == 0:
            return
        settings = self.settings
        exact = settings.estep == "exact"
        if sweeps is None:
            sweeps = 1 if exact else settings.sweeps_per_visit
        if restart:
            self.visits.data[rows] = 0
        self._withdraw(rows)
        n_blocks = settings.n_blocks
        alpha = settings.voter_concentration
        for _ in range(sweeps):
            cells, local, nu, role_statistic, counts = (
                self._exact(rows) if exact else self._sweep(rows)
            )
            self.visits.data[rows] += 1
            if step is not None:
                gain = np.full(rows.size, step)
            elif settings.gain == "replace":
                gain = np.ones(rows.size)
            else:
                gain = 1.0 / self.visits.data[rows]
                if settings.step_floor > 0:
                    gain = np.maximum(gain, settings.step_floor)
            if self.s_nu is not None and self.s_n is not None:
                delta = gain[local][:, np.newaxis] * (nu - self.s_nu.data[cells])
                self.s_nu.data[cells] += delta
                item = self.cell_item.data[cells]
                np.add.at(self.s_phi.data, (item[:, np.newaxis], np.arange(n_blocks)), delta)
                change = gain[:, np.newaxis, np.newaxis, np.newaxis] * (
                    counts - self.s_n.data[rows]
                )
                self.s_n.data[rows] += change
                self.s_counts += change.sum(axis=0)
                if self.s_joint is not None:
                    self.s_joint.data[cells] += gain[local][:, np.newaxis, np.newaxis] * (
                        self._joint - self.s_joint.data[cells]
                    )
            self.cell_stored.data[cells] = True
            self.s_theta.data[rows] += gain[:, np.newaxis] * (
                role_statistic - self.s_theta.data[rows]
            )
            self.theta.data[rows] = _normalised(
                np.maximum(self.s_theta.data[rows] + alpha - 1.0, 0.0)
            )
        self._include(rows)
        self.included.data[rows] = True

    def refresh(self, step: float = 1.0) -> None:
        """The shared M step: ``phi`` from ``S_phi``, the response model from ``S_n``.

        With ``recomputed`` contributions, ``S`` first moves by ``step`` toward the counts
        read on the current roles and blocks.
        """
        settings = self.settings
        if settings.contributions == "recomputed":
            size = self.n_items
            self.s_phi.data[:size] += step * (self.c_phi.data[:size] - self.s_phi.data[:size])
            self.s_counts += step * (self.c_counts - self.s_counts)
        opened = self.opened_items
        beta = settings.item_concentration
        self.phi.data[opened] = _normalised(
            np.maximum(np.maximum(self.s_phi.data[opened], 0.0) + beta - 1.0, 0.0)
        )
        assert self.response is not None
        self.response = self.response_model.update(np.maximum(self.s_counts, 0.0), self.response)
        self._set_law()

    def _set_law(self) -> None:
        assert self.response is not None
        self.log_law = self.response_model.log_probabilities(self.response)
        self.law = np.exp(self.log_law)

    # Starting ----------------------------------------------------------------------------

    def start(self, snapshot: Snapshot, start: Start) -> None:
        """Load a snapshot and the parameters a batch fit found on it.

        The roles are drawn from the memberships, the blocks of the cells from ``phi``;
        the statistics are empty until :meth:`settle` fills them.
        """
        members, items = snapshot.members, snapshot.items
        self._join(members)
        self._open(items)
        self.theta.data[members] = start.voter_memberships
        self.phi.data[items] = start.item_memberships
        self.response = start.response
        self._set_law()
        n_blocks = self.settings.n_blocks
        self.roles.data[members] = _draw(
            self.rng.random((members.size, n_blocks)),
            np.repeat(start.voter_memberships[:, np.newaxis, :], n_blocks, axis=1),
        )
        rows, columns = np.nonzero(snapshot.shown)
        self._show(members[rows], items[columns])
        voted = snapshot.levels[rows, columns] > 0
        self._vote(
            members[rows[voted]], items[columns[voted]], snapshot.levels[rows, columns][voted]
        )

    def settle(self, *, iterations: int = 60, burn_in: int = 20) -> None:
        """Fill the statistics by passes over every present member, with the steps of the note.

        This is Algorithm 1 of the note on the current table (a batch SAEM-Gibbs fit when
        started from scratch). Afterwards each member counts ``iterations - burn_in`` visits.
        """
        present = self.present_members
        exact = self.settings.estep == "exact"
        for t in range(1, iterations + 1):
            step = 1.0 if exact else step_size(t, burn_in)
            self.visit(present, sweeps=1, step=step)
            self.refresh(step)
        self.visits.data[present] = max(1, iterations - burn_in)

    @classmethod
    def uniform_start(cls, snapshot: Snapshot, settings: Settings, *, seed: int = 0) -> Start:
        """Random memberships near uniform and the initial parameters of the engine."""
        rng = np.random.default_rng(seed)
        n_groups, n_blocks = settings.n_groups, settings.n_blocks
        theta = rng.dirichlet(np.full(n_groups, 5.0), size=snapshot.members.size)
        phi = rng.dirichlet(np.full(n_blocks, 5.0), size=snapshot.items.size)
        response = OrdinalProbit().initial_parameters(
            (n_groups, n_blocks), snapshot.vote_matrix(), rng
        )
        return Start(theta, phi, response)

    # The loop ----------------------------------------------------------------------------

    def apply(self, batch: Batch, *, track_free_energy: bool = False) -> IntArray:
        """Apply one batch of events, as Algorithm 3 does. Returns the members visited.

        With ``track_free_energy`` (exact E step), the free energy is also read after the
        events and before any visit, the stored posteriors extended to the new data
        (:meth:`_extend`, :meth:`_revote`), in ``free_energy_after_events``: what the
        batch adds is then split into a part of the data and a part of the algorithm.
        """
        touched = batch.touched_members
        if batch.member.size:
            members_after = max(self.n_members, int(np.max(batch.member)) + 1)
            items_after = max(self.n_items, int(np.max(batch.item)) + 1)
            self._ensure(members_after, items_after)
        self._withdraw(touched)
        joins = batch.of_kind(Kind.JOIN)
        self._join(batch.member[joins])
        self._open(batch.item[batch.of_kind(Kind.OPEN)])
        shows = batch.of_kind(Kind.SHOW)
        self._show(batch.member[shows], batch.item[shows])
        votes = batch.of_kind(Kind.VOTE)
        tracking = track_free_energy and self.s_joint is not None
        if tracking and votes.size:
            keys = (batch.member[votes] * (1 << 32) + batch.item[votes]).tolist()
            positions = np.fromiter((self.cell_index[key] for key in keys), dtype=np.int64)
            revoted = positions[self.cell_stored.data[positions]]
            states_before = self.cell_state.data[revoted].copy()
        self._vote(batch.member[votes], batch.item[votes], batch.level[votes])
        if tracking:
            if votes.size:
                self._revote(revoted, states_before)
            self._extend(touched)
            self.free_energy_after_events = self.free_energy()
        before = self.operations
        self.visit(touched, restart=True)
        self.batches += 1
        if self.batches % self.settings.refresh_every == 0:
            self.refresh()
        self.event_operations += self.operations - before
        if self.settings.pass_every and self.batches % self.settings.pass_every == 0:
            before = self.operations
            self.visit(self.present_members, sweeps=1)
            self.refresh()
            self.pass_operations += self.operations - before
        return touched

    # Reading the state -------------------------------------------------------------------

    def predictive(self, members: IntArray, items: IntArray) -> FloatArray:
        """Shape (cells, K + 1): the law of the state of each cell under ``theta`` and ``phi``.

        ``sum_l phi[j, l] sum_q theta[i, q] F[q, l, s]``: the predictive of the memberships,
        not of the posterior of the roles.
        """
        theta = self.theta.data[members]
        phi = self.phi.data[items]
        law: FloatArray = np.einsum("nq,nl,qls->ns", theta, phi, self.law)
        return law

    def free_energy(self) -> float:
        """The free energy of Neal and Hinton (1998), at the stored posteriors and parameters.

        ``sum_i (E_q_i log p(y_i, z_i, w_i) + H(q_i)) + log prior``, over the members visited
        at least once, ``q_i`` the exact posterior of member ``i`` at its last visit. It is a
        lower bound of the objective of the engine (log-likelihood plus log prior), equal to
        it when every ``q_i`` is the posterior under the current parameters. With the exact E
        step and ``gain="replace"``, no visit and no refresh lowers it on a fixed table.

        Raises:
            ValueError: With the sampled E step, which keeps no posterior.
        """
        settings = self.settings
        if settings.estep != "exact" or self.s_n is None or self.s_nu is None:
            raise ValueError("the free energy needs the exact E step")
        rows = np.flatnonzero(self.included.data[: self.n_members])
        cells = self._cells_of(rows) if rows.size else np.zeros(0, dtype=np.int64)
        log_theta = np.log(np.maximum(self.theta.data[rows], _TINY))
        item = self.cell_item.data[cells]
        log_phi = np.log(np.maximum(self.phi.data[item], _TINY))
        energy = float((self.s_theta.data[rows] * log_theta).sum())
        energy += float((self.s_nu.data[cells] * log_phi).sum())
        energy += float((self.s_n.data[rows].sum(axis=0) * self.log_law).sum())
        energy += float(self.entropy.data[rows].sum())
        alpha, beta = settings.voter_concentration, settings.item_concentration
        if alpha != 1.0:
            energy += (alpha - 1.0) * float(log_theta.sum())
        if beta != 1.0:
            opened = self.opened_items
            energy += (beta - 1.0) * float(np.log(np.maximum(self.phi.data[opened], _TINY)).sum())
        return energy

    def shown_matrix(self, members: IntArray, items: IntArray) -> tuple[IntArray, BoolArray]:
        """Levels and shown cells of the state, on these members and propositions."""
        row = np.full(self.n_members, -1, dtype=np.int64)
        row[members] = np.arange(members.size)
        column = np.full(self.n_items, -1, dtype=np.int64)
        column[items] = np.arange(items.size)
        cm = self.cell_member.data[: self.n_cells]
        ci = self.cell_item.data[: self.n_cells]
        inside = (row[cm] >= 0) & (column[ci] >= 0)
        levels = np.zeros((members.size, items.size), dtype=np.int64)
        shown = np.zeros((members.size, items.size), dtype=np.bool_)
        shown[row[cm[inside]], column[ci[inside]]] = True
        levels[row[cm[inside]], column[ci[inside]]] = self.cell_state.data[: self.n_cells][inside]
        return levels, shown
