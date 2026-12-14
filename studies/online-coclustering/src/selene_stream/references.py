# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""What the online estimator is compared with: the objective, a cold refit, the truth.

Three references, all read on a snapshot of the table at one instant:

- :func:`evaluate` scores any memberships and response tables on the snapshot with the
  exact expectation step of the engine (``_expect``): the objective of the engine,
  log-likelihood plus log prior, and the posterior of the roles;
- :func:`cold_fit` refits the engine's ``MixedMembershipBlockModel`` (exact EM) from
  scratch on the snapshot: the best the batch estimator reaches on the same table;
- :func:`truth_parameters` gives the parameters of the simulator at that instant, whose
  objective is the yardstick of the statistical error.

The three errors of the study are then: warm against cold (what being online costs),
cold against truth (what the finite table costs), warm against truth (their sum).
"""

import time
from dataclasses import dataclass

import numpy as np

from civiqhub_selene.blocks import LatentBlockModel, MixedMembershipBlockModel
from civiqhub_selene.blocks._arrays import BoolArray, FloatArray, IntArray
from civiqhub_selene.blocks.mixed import _expect, _profiles
from civiqhub_selene.blocks.responses import OrdinalProbit
from civiqhub_selene.blocks.starts import FixedStart, SpectralStart
from selene_stream.events import Snapshot
from selene_stream.online import OnlineMixedMembership, Start
from selene_stream.simulate import Truth
from selene_stream.world import N_LEVELS, Tables

__all__ = [
    "Evaluation",
    "Fit",
    "cold_fit",
    "evaluate",
    "one_hot_states",
    "truth_parameters",
    "warm_parameters",
]

_TINY = 1e-300


@dataclass(frozen=True, eq=False)
class Fit:
    """Parameters on the members and propositions of a snapshot.

    Attributes:
        voter_memberships: Shape (members, Q), in the order of the snapshot.
        item_memberships: Shape (items, L), in the order of the snapshot.
        tables: The tables of the response model.
        seconds: Wall-clock time of the fit, 0 when nothing was fitted.
    """

    voter_memberships: FloatArray
    item_memberships: FloatArray
    tables: Tables
    seconds: float = 0.0

    def start(self) -> Start:
        """The same parameters, as a start of the online estimator."""
        return Start(self.voter_memberships, self.item_memberships, self.tables.parameters())


@dataclass(frozen=True, eq=False)
class Evaluation:
    """The exact expectation step at some parameters, on one snapshot.

    Attributes:
        objective: Log-likelihood plus log prior, as the engine maximises it.
        log_likelihood: The observed log-likelihood.
        n_cells: Shown cells of the snapshot; ``objective / n_cells`` compares instants.
        role_by_block: Shape (members, L, Q): posterior of the role of each member on
            each block.
    """

    objective: float
    log_likelihood: float
    n_cells: int
    role_by_block: FloatArray


def one_hot_states(levels: IntArray, shown: BoolArray) -> FloatArray:
    """Shape (members, items, K + 1): the indicator of the state of each shown cell."""
    states = np.zeros((*levels.shape, N_LEVELS + 1))
    rows, columns = np.nonzero(shown)
    states[rows, columns, levels[rows, columns]] = 1.0
    return states


def evaluate(
    snapshot: Snapshot,
    fit: Fit,
    *,
    voter_concentration: float = 1.2,
    item_concentration: float = 1.0,
) -> Evaluation:
    """Score ``fit`` on ``snapshot`` with the exact expectation step of the engine."""
    n_groups, n_blocks = fit.tables.shape
    logs = OrdinalProbit().log_probabilities(fit.tables.parameters())
    expectation = _expect(
        one_hot_states(snapshot.levels, snapshot.shown),
        snapshot.shown,
        fit.voter_memberships,
        fit.item_memberships,
        logs,
        _profiles(n_groups, n_blocks),
    )
    objective = expectation.log_likelihood
    if voter_concentration != 1.0:
        objective += (voter_concentration - 1.0) * float(
            np.log(np.maximum(fit.voter_memberships, _TINY)).sum()
        )
    if item_concentration != 1.0:
        objective += (item_concentration - 1.0) * float(
            np.log(np.maximum(fit.item_memberships, _TINY)).sum()
        )
    return Evaluation(
        objective=float(objective),
        log_likelihood=float(expectation.log_likelihood),
        n_cells=int(snapshot.shown.sum()),
        role_by_block=expectation.role_by_block,
    )


def cold_fit(
    snapshot: Snapshot,
    n_groups: int,
    n_blocks: int,
    *,
    seed: int = 0,
    n_starts: int = 3,
    voter_concentration: float = 1.2,
    item_concentration: float = 1.0,
    max_iterations: int = 200,
) -> Fit:
    """Refit the engine's exact EM from scratch on the snapshot; keep the best start.

    Two candidates: the mixed model started from a spectral latent block model, and the
    mixed model from ``n_starts`` random starts. The one with the larger objective wins.
    """
    votes = snapshot.vote_matrix()
    tic = time.perf_counter()
    single = LatentBlockModel(
        n_groups=n_groups, n_blocks=n_blocks, initialization=SpectralStart()
    ).estimate(votes, seed=seed)
    candidates = [
        MixedMembershipBlockModel(
            n_groups=n_groups,
            n_blocks=n_blocks,
            voter_concentration=voter_concentration,
            item_concentration=item_concentration,
            max_iterations=max_iterations,
            n_starts=n_starts,
        )
        .estimate(votes, seed=seed)
        .value
    ]
    if single.value is not None:
        spectral = MixedMembershipBlockModel(
            n_groups=n_groups,
            n_blocks=n_blocks,
            voter_concentration=voter_concentration,
            item_concentration=item_concentration,
            max_iterations=max_iterations,
            n_starts=1,
            initialization=FixedStart.from_coclustering(single.value),
        ).estimate(votes, seed=seed)
        candidates.append(spectral.value)
    best = max((c for c in candidates if c is not None), key=lambda value: value.objective)
    seconds = time.perf_counter() - tic
    table = best.coclusters
    tables = Tables(
        vote_rate=np.asarray(table.vote_rate, dtype=np.float64),
        latent_mean=np.asarray(table.latent_mean, dtype=np.float64),
        latent_spread=np.asarray(table.latent_spread, dtype=np.float64),
    )
    return Fit(
        voter_memberships=np.asarray(best.group_memberships, dtype=np.float64),
        item_memberships=np.asarray(best.block_memberships, dtype=np.float64),
        tables=tables,
        seconds=seconds,
    )


def truth_parameters(truth: Truth, snapshot: Snapshot) -> Fit:
    """The parameters of the simulator at the instant of the snapshot, on its rows."""
    time_ = snapshot.time
    memberships = truth.memberships_at(time_)
    return Fit(
        voter_memberships=memberships[snapshot.members],
        item_memberships=truth.item_memberships[snapshot.items],
        tables=truth.tables.at(time_),
    )


def warm_parameters(state: OnlineMixedMembership, snapshot: Snapshot) -> Fit:
    """The parameters the online estimator holds, on the rows of the snapshot."""
    assert state.response is not None
    response = state.response
    return Fit(
        voter_memberships=state.theta.data[snapshot.members].copy(),
        item_memberships=state.phi.data[snapshot.items].copy(),
        tables=Tables(
            vote_rate=np.asarray(response.vote_rate, dtype=np.float64).copy(),
            latent_mean=np.asarray(response.latent_mean, dtype=np.float64).copy(),
            latent_spread=np.asarray(response.latent_spread, dtype=np.float64).copy(),
        ),
    )
