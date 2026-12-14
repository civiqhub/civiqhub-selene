# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Experiment E2: a fixed table, and visits imposed from outside.

The purest form of the online estimator as a dynamical system: every cell is there from the
start, nothing new arrives, and the "events" only choose which members are visited at each
batch, as the activity of a Project would. On such a table the exact incremental EM has a
Lyapunov function, its free energy, whatever the order of the visits (statement 2 of the
positioning note), and near its fixed point the error contracts at a rate set by the rate of
EM, the share of the cells visited per batch and the period of the passes.

- :func:`fixed_table` draws a table from the model: memberships, roles, ``cells_per_member``
  shown cells per member, their blocks and states;
- :func:`visit_plan` draws the members visited at each batch, uniformly or by a Zipf law of
  activity;
- :func:`follow` runs an online state along a plan and records, at every batch, the
  expected counts per shown cell ``s_b``, the share of the cells visited and, with the exact
  E step, the free energy after every visit and every refresh.
"""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from civiqhub_selene.blocks._arrays import FloatArray, IntArray
from selene_stream.events import Snapshot
from selene_stream.online import OnlineMixedMembership
from selene_stream.world import MembershipLaw, Tables

__all__ = ["FixedTable", "Trace", "fixed_table", "follow", "visit_plan"]


@dataclass(frozen=True, eq=False)
class FixedTable:
    """A table drawn from the model once and for all, with its truth.

    Attributes:
        snapshot: The table: members ``0..M-1``, propositions ``0..P-1``, instant 0.
        tables: The true tables.
        voter_memberships: Shape (M, Q).
        item_memberships: Shape (P, L).
        roles: Shape (M, L).
    """

    snapshot: Snapshot
    tables: Tables
    voter_memberships: FloatArray
    item_memberships: FloatArray
    roles: IntArray


def fixed_table(
    tables: Tables,
    *,
    n_members: int = 400,
    n_items: int = 60,
    cells_per_member: int = 10,
    pure: float = 0.75,
    seed: int = 0,
) -> FixedTable:
    """Draw a table from the mixed-membership model with ``cells_per_member`` cells each.

    Each member is shown ``cells_per_member`` distinct propositions drawn uniformly; each
    shown cell draws its block from ``phi`` of its proposition and its state from the
    tables at the role of the member on that block.
    """
    if not 1 <= cells_per_member <= n_items:
        raise ValueError("cells_per_member is from 1 to n_items")
    n_groups, n_blocks = tables.shape
    rng = np.random.default_rng(seed)
    theta = MembershipLaw.uniform(n_groups, pure=pure).draw(n_members, rng)
    phi = MembershipLaw.uniform(n_blocks, pure=0.8).draw(n_items, rng)
    roles = (
        rng.random((n_members, n_blocks))[..., np.newaxis]
        >= np.cumsum(theta, axis=1)[:, np.newaxis, :-1]
    ).sum(axis=2)
    shown = np.zeros((n_members, n_items), dtype=np.bool_)
    for member in range(n_members):
        shown[member, rng.choice(n_items, size=cells_per_member, replace=False)] = True
    rows, columns = np.nonzero(shown)
    blocks = (rng.random(rows.size)[:, np.newaxis] >= np.cumsum(phi[columns], axis=1)[:, :-1]).sum(
        axis=1
    )
    laws = tables.state_probabilities()[roles[rows, blocks], blocks]  # (cells, K + 1)
    states = (rng.random(rows.size)[:, np.newaxis] >= np.cumsum(laws, axis=1)[:, :-1]).sum(axis=1)
    levels = np.zeros((n_members, n_items), dtype=np.int64)
    levels[rows, columns] = states
    snapshot = Snapshot(
        0.0, np.arange(n_members, dtype=np.int64), np.arange(n_items, dtype=np.int64), levels, shown
    )
    return FixedTable(snapshot, tables, theta, phi, roles.astype(np.int64))


def visit_plan(
    n_members: int,
    *,
    activity: Literal["uniform", "zipf"],
    per_batch: int,
    n_batches: int,
    seed: int = 0,
    exponent: float = 1.0,
) -> list[IntArray]:
    """The members visited at each batch: ``per_batch`` distinct members, by activity.

    With ``"zipf"``, the member of rank ``k`` in a random order has the weight
    ``k ** -exponent``.
    """
    rng = np.random.default_rng(seed)
    if activity == "uniform":
        weights = np.ones(n_members)
    else:
        weights = np.empty(n_members)
        weights[rng.permutation(n_members)] = np.arange(1, n_members + 1) ** -exponent
    weights /= weights.sum()
    return [
        np.sort(rng.choice(n_members, size=per_batch, replace=False, p=weights))
        for _ in range(n_batches)
    ]


@dataclass
class Trace:
    """What :func:`follow` records.

    Attributes:
        s_hat: Shape (batches + 1, Q, L, K + 1): ``S_n / |Omega|`` after each batch, the
            start first.
        visited_share: Shape (batches,): ``sum of |Omega_i|`` over the members visited,
            over ``|Omega|``; ``nan`` for a batch with a pass.
        passes: Shape (batches,): the batch ends with a pass.
        free_energy: With the exact E step, the free energy after every visit and every
            refresh, in order; empty otherwise.
    """

    s_hat: FloatArray
    visited_share: FloatArray
    passes: np.ndarray
    free_energy: list[float] = field(default_factory=list)


def follow(
    state: OnlineMixedMembership,
    plan: list[IntArray],
    *,
    pass_every: int | None,
    track_free_energy: bool = False,
    visit_one_by_one: bool = False,
    stop_below: float | None = None,
) -> Trace:
    """Visit the members of each batch of ``plan``, refresh, and pass every ``pass_every``.

    The state is already started on the table. A visit does not restart the count of
    visits of a member: its cells have not changed. With ``visit_one_by_one`` the members
    of a batch are visited one after the other, and the free energy is read after each.
    With ``stop_below``, the run stops once every increment ``||s_b - s_{b-1}||_1`` of the
    last ``pass_every`` batches (the last one without passes) is under it.
    """
    n_cells = max(state.n_cells, 1)
    cells_of = np.bincount(state.cell_member.data[: state.n_cells], minlength=state.n_members)
    present = state.present_members
    exact = state.settings.estep == "exact"
    s_hat = [state.s_counts / n_cells]
    shares, passes = [], []
    energy: list[float] = []
    for index, rows in enumerate(plan, start=1):
        if visit_one_by_one:
            for row in rows:
                state.visit(np.array([row]))
                if track_free_energy and exact:
                    energy.append(state.free_energy())
        else:
            state.visit(rows)
            if track_free_energy and exact:
                energy.append(state.free_energy())
        state.refresh()
        if track_free_energy and exact:
            energy.append(state.free_energy())
        with_pass = bool(pass_every) and index % int(pass_every or 1) == 0
        if with_pass:
            state.visit(present, sweeps=1)
            state.refresh()
            if track_free_energy and exact:
                energy.append(state.free_energy())
        shares.append(np.nan if with_pass else float(cells_of[rows].sum()) / n_cells)
        passes.append(with_pass)
        s_hat.append(state.s_counts / n_cells)
        if stop_below is not None:
            span = int(pass_every or 1)
            if len(s_hat) > span:
                recent = np.abs(np.diff(np.array(s_hat[-span - 1 :]), axis=0)).sum(axis=(1, 2, 3))
                if float(recent.max()) < stop_below:
                    break
    return Trace(np.array(s_hat), np.array(shares), np.array(passes), energy)
