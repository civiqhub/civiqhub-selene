# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""What a run records: cheap measures at every batch, costly ones at checkpoints.

At every batch (:func:`batch_record`), from the state alone and the events of the batch:

- the load: events by kind, members touched, elementary operations of the event path and
  of the passes, seconds;
- the prequential score (Dawid 1984): the log-probability of the level of each vote of the
  batch, given that the cell is voted, under the state *before* the batch, and the same
  score under the truth (the roles and tables of the simulator); their gap is the regret
  of the estimator on data it has not seen;
- the effective gain of the shared tables, ``||S_b - S_{b-1}||_1 / ||S_{b-1}||_1``, for
  ``S_phi`` and ``S_n``: Algorithm 3 has no global step, this is the step it takes;
- the edge of the domain: the smallest ``phi``, the zeros of ``S_phi``, the smallest vote
  rate and state probability, the smallest share of a group and of a block, the groups
  whose share falls under ``1 / (10 Q)``;
- the free energy, with the exact E step.

At a checkpoint (:func:`checkpoint_record`), on the snapshot of the table at that instant:
the objective (log-likelihood plus log prior) and the log-likelihood per shown cell of the
warm state, of a cold refit and of the truth (the three errors of the study; the truth is
read on its log-likelihood, since its pure members sit on the edge of the simplex where the
prior is minus infinity), and the errors of each against the truth after matching groups
and blocks (:mod:`selene_stream.align`), on the members with at least one shown cell.
With a cold refit, the zeros of ``phi`` are sorted (:func:`zero_record`): a warm zero is a
*target* zero when the cold refit, its blocks matched to the warm ones, has a zero there
too, *spurious* when the cold value exceeds ``1e-3``, and *between* otherwise.

At the batches of the plan, the local setpoint (:func:`setpoint_record`): the engine's exact
EM run from the warm state on the table seen so far (:mod:`selene_stream.polish`), and the
algorithmic error ``e_b = ||s_warm - s_pol||_1`` on the expected counts per shown cell.

At every batch, if asked, the matching of the warm state to the truth (:func:`label_record`),
whose changes are the label changes of the run.
"""

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from civiqhub_selene.blocks._arrays import FloatArray, IntArray
from selene_stream.align import Matching, errors, match
from selene_stream.events import Batch, Kind, Snapshot
from selene_stream.online import OnlineMixedMembership
from selene_stream.polish import polish
from selene_stream.references import Fit, cold_fit, evaluate, truth_parameters, warm_parameters
from selene_stream.simulate import Truth
from selene_stream.world import Tables

__all__ = [
    "Cold",
    "Shared",
    "batch_record",
    "checkpoint_record",
    "label_record",
    "level_scores",
    "setpoint_record",
    "shared_tables",
    "zero_record",
]

_TINY = 1e-300
ZERO = 1e-6
"""Under this value a membership or a statistic counts as near the edge (cheap, per batch)."""
ZERO_PHI = 1e-12
"""Under this value an entry of ``phi`` is a zero of the protocol."""
CLEAR = 1e-3
"""A warm zero is spurious when the matched cold value exceeds this one."""


@dataclass(frozen=True, eq=False)
class Cold:
    """The cold reference of a checkpoint.

    Attributes:
        raw: The engine's refit from scratch (generalised M step of the probit, stopped by
            the engine's own rule).
        reference: What the checkpoint compares with: ``raw`` itself, or ``raw`` polished
            by exact EM (exact M step) until the relative change of the objective falls
            under 1e-10.
        polish_iterations: Iterations of that polish (0 without).
        polish_converged: The polish reached its tolerance.
    """

    raw: Fit
    reference: Fit
    polish_iterations: int = 0
    polish_converged: bool = False


@dataclass(frozen=True, eq=False)
class Shared:
    """A copy of the shared tables of the state, to measure the step of the next batch."""

    s_phi: FloatArray
    s_counts: FloatArray


def shared_tables(state: OnlineMixedMembership) -> Shared:
    """Copy the shared tables ``S_phi`` (opened propositions) and ``S_n``."""
    opened = state.opened_items
    s_phi = np.zeros_like(state.s_phi.data)
    s_phi[opened] = state.s_phi.data[opened]
    return Shared(s_phi, state.s_counts.copy())


def _gain(before: FloatArray, after: FloatArray) -> float:
    size = min(before.shape[0], after.shape[0])
    moved = float(np.abs(after[:size] - before[:size]).sum() + np.abs(after[size:]).sum())
    scale = float(np.abs(before).sum())
    return moved / scale if scale > 0 else float("nan")


def level_scores(
    state: OnlineMixedMembership, members: IntArray, items: IntArray, levels: IntArray
) -> FloatArray:
    """Log-probability of each vote level given that the cell is voted, under the state.

    A member or a proposition the state has not seen yet reads at uniform memberships.
    """
    settings = state.settings
    n_groups, n_blocks = settings.n_groups, settings.n_blocks
    theta = np.full((members.size, n_groups), 1.0 / n_groups)
    known = (members < state.n_members) & state.present.data[
        np.minimum(members, state.n_members - 1)
    ]
    theta[known] = state.theta.data[members[known]]
    phi = np.full((items.size, n_blocks), 1.0 / n_blocks)
    opened = (items < state.n_items) & state.opened.data[np.minimum(items, state.n_items - 1)]
    phi[opened] = state.phi.data[items[opened]]
    law = np.einsum("nq,nl,qls->ns", theta, phi, state.law)
    voted = law[:, 1:].sum(axis=1)
    picked = law[np.arange(levels.size), levels]
    scores: FloatArray = np.log(np.maximum(picked, _TINY)) - np.log(np.maximum(voted, _TINY))
    return scores


def _truth_scores(
    truth: Truth, time: float, members: IntArray, items: IntArray, levels: IntArray
) -> FloatArray:
    roles = truth.roles_at(time)[members]  # (votes, L)
    phi = truth.item_memberships[items]  # (votes, L)
    law = truth.tables.at(time).state_probabilities()  # (Q, L, S)
    n_blocks = phi.shape[1]
    by_block = law[roles, np.arange(n_blocks)]  # (votes, L, S)
    mixed = np.einsum("nl,nls->ns", phi, by_block)
    picked = mixed[np.arange(levels.size), levels]
    scores: FloatArray = np.log(np.maximum(picked, _TINY)) - np.log(
        np.maximum(mixed[:, 1:].sum(axis=1), _TINY)
    )
    return scores


def batch_record(
    state: OnlineMixedMembership,
    batch: Batch,
    *,
    before: Shared,
    scores: FloatArray,
    truth_scores: FloatArray,
    operations: tuple[int, int],
    seconds: float,
) -> dict[str, Any]:
    """The measures of one batch, read after it was applied. See the module docstring.

    Args:
        state: The state after the batch.
        batch: The batch.
        before: The shared tables before the batch.
        scores: Level scores of the votes of the batch under the state before it.
        truth_scores: The same under the truth.
        operations: Operations of the event path and of the pass, for this batch.
        seconds: Wall-clock time of the batch.
    """
    settings = state.settings
    n_groups = settings.n_groups
    after = shared_tables(state)
    present = state.present_members
    opened = state.opened_items
    theta = state.theta.data[present]
    phi = state.phi.data[opened]
    group_share = theta.mean(axis=0) if present.size else np.full(n_groups, np.nan)
    block_share = phi.mean(axis=0) if opened.size else np.full(settings.n_blocks, np.nan)
    assert state.response is not None
    record: dict[str, Any] = {
        "batch": state.batches,
        "time": batch.end,
        "joins": int(batch.of_kind(Kind.JOIN).size),
        "opens": int(batch.of_kind(Kind.OPEN).size),
        "shows": int(batch.of_kind(Kind.SHOW).size),
        "votes": int(batch.of_kind(Kind.VOTE).size),
        "touched": int(batch.touched_members.size),
        "members": int(present.size),
        "items": int(opened.size),
        "cells": int(state.n_cells),
        "operations_events": int(operations[0]),
        "operations_pass": int(operations[1]),
        "seconds": float(seconds),
        "score": float(scores.sum()),
        "score_truth": float(truth_scores.sum()),
        "gain_phi": _gain(before.s_phi, after.s_phi),
        "gain_counts": _gain(before.s_counts, after.s_counts),
        "phi_min": float(np.min(phi)) if phi.size else float("nan"),
        "phi_zeros": int((phi < ZERO).sum()),
        "s_phi_zeros": int((state.s_phi.data[opened] < ZERO).sum()),
        "rate_min": float(np.min(state.response.vote_rate)),
        "law_min": float(np.min(state.law)),
        "group_share_min": float(np.min(group_share)),
        "block_share_min": float(np.min(block_share)),
        "group_deaths": int((group_share < 1.0 / (10 * n_groups)).sum()),
        "state_bytes": state.state_bytes(),
    }
    if settings.estep == "exact":
        record["free_energy"] = state.free_energy()
    return record


def zero_record(warm: Fit, cold: Fit, snapshot: Snapshot) -> dict[str, Any]:
    """Sort the zeros of the warm ``phi`` against the cold refit (see the module docstring).

    Read on the propositions with at least one shown cell. The blocks of the cold refit
    are matched to those of the warm state by :func:`selene_stream.align.match`. The
    entries are returned as ``[proposition, block]`` pairs, in the labels of the warm
    state, so that the persistence of a zero can be read from one checkpoint to the next.
    """
    matching = match(cold.tables, cold.item_memberships, warm.tables, warm.item_memberships)
    blocks = np.array(matching.blocks, dtype=np.int64)
    seen = snapshot.shown.any(axis=0)
    items = snapshot.items[seen]
    warm_phi = warm.item_memberships[seen]
    cold_phi = cold.item_memberships[seen][:, blocks]
    warm_zero = warm_phi < ZERO_PHI
    target = warm_zero & (cold_phi < ZERO_PHI)
    spurious = warm_zero & (cold_phi > CLEAR)
    between = warm_zero & ~target & ~spurious

    def pairs(mask: np.ndarray) -> list[list[int]]:
        rows, columns = np.nonzero(mask)
        return [[int(items[r]), int(c)] for r, c in zip(rows, columns, strict=True)]

    return {
        "zeros_entries": int(warm_phi.size),
        "zeros_warm": int(warm_zero.sum()),
        "zeros_cold": int((cold_phi < ZERO_PHI).sum()),
        "zeros_target": int(target.sum()),
        "zeros_spurious": int(spurious.sum()),
        "zeros_between": int(between.sum()),
        "zeros_warm_pairs": pairs(warm_zero),
        "zeros_spurious_pairs": pairs(spurious),
    }


def label_record(state: OnlineMixedMembership, truth: Truth, time: float) -> Matching:
    """The matching of the warm state to the truth at ``time``, on the opened propositions."""
    assert state.response is not None
    opened = state.opened_items
    response = state.response
    tables = Tables(
        vote_rate=np.asarray(response.vote_rate, dtype=np.float64),
        latent_mean=np.asarray(response.latent_mean, dtype=np.float64),
        latent_spread=np.asarray(response.latent_spread, dtype=np.float64),
    )
    true_tables = truth.tables.at(time)
    if tables.shape != true_tables.shape:
        settings = state.settings
        return Matching(
            tuple(range(settings.n_groups)), tuple(range(settings.n_blocks)), float("nan")
        )
    return match(tables, state.phi.data[opened], true_tables, truth.item_memberships[opened])


def setpoint_record(
    state: OnlineMixedMembership,
    snapshot: Snapshot,
    *,
    iterations: int = 300,
    fit_from: int = 100,
    floor: float = 1e-11,
    full_budget: int | None = None,
    full_tolerance: float = 1e-10,
) -> dict[str, Any]:
    """The local setpoint of the state on ``snapshot`` and the algorithmic error ``e_b``.

    ``s_pol`` is the Aitken limit of :func:`selene_stream.polish.polish` run for
    ``iterations`` from the warm parameters; ``e`` is ``||s_warm - s_pol||_1`` and ``e_raw``
    the same without the extrapolation. A batch whose Aitken correction exceeds half of
    ``e`` is ``flagged``. With ``full_budget``, EM is also run until the relative change of
    its objective falls under ``full_tolerance`` (the control of the extrapolation):
    ``e_full`` is then the error to that state.
    """
    settings = state.settings
    alpha, beta = settings.voter_concentration, settings.item_concentration
    warm = warm_parameters(state, snapshot)
    n_cells = max(int(snapshot.shown.sum()), 1)
    s_warm = state.s_counts / n_cells
    tic = time.perf_counter()
    polished = polish(
        snapshot,
        warm,
        voter_concentration=alpha,
        item_concentration=beta,
        iterations=iterations,
        fit_from=fit_from,
        floor=floor,
    )
    seconds = time.perf_counter() - tic
    e = float(np.abs(s_warm - polished.s_aitken).sum())
    correction = polished.aitken_correction
    record: dict[str, Any] = {
        "batch": state.batches,
        "time": snapshot.time,
        "cells": n_cells,
        "e": e,
        "e_raw": float(np.abs(s_warm - polished.s_hat).sum()),
        "aitken_correction": correction,
        "flagged": bool(correction > 0.5 * e),
        "rho": polished.rho,
        "rho_late": polished.rho_late,
        "stable": polished.stable,
        "window": list(polished.window),
        "shifted": polished.shifted,
        "objective_per_cell_start": polished.objective_start / n_cells,
        "objective_per_cell_pol": polished.objective / n_cells,
        "s_warm": s_warm.ravel().tolist(),
        "s_pol": polished.s_aitken.ravel().tolist(),
        "seconds": seconds,
    }
    if full_budget is not None:
        full = polish(
            snapshot,
            warm,
            voter_concentration=alpha,
            item_concentration=beta,
            iterations=full_budget,
            tolerance=full_tolerance,
            fit_from=fit_from,
            floor=floor,
        )
        e_full = float(np.abs(s_warm - full.s_hat).sum())
        record["e_full"] = e_full
        record["full_iterations"] = full.iterations
        record["full_converged"] = full.converged
        record["full_gap"] = abs(e - e_full) / e_full if e_full > 0 else float("nan")
        record["objective_per_cell_full"] = full.objective / n_cells
    return record


def checkpoint_record(
    state: OnlineMixedMembership,
    snapshot: Snapshot,
    truth: Truth,
    *,
    cold: bool = True,
    seed: int = 0,
    previous: Matching | None = None,
    cold_cache: dict[float, Cold] | None = None,
    polish_cold: bool = False,
) -> tuple[dict[str, Any], Matching, Fit | None]:
    """The measures of a checkpoint on ``snapshot``. See the module docstring.

    ``cold_cache`` keeps the cold references by instant: runs on the same event log share
    them, since a cold fit does not depend on the online estimator. With ``polish_cold``,
    the reference is the engine's refit polished by exact EM (:class:`Cold`); the raw refit
    is then also recorded, under the name ``coldraw``.

    Returns the record, the matching of the warm state (to count label switches against
    the ``previous`` one) and the cold reference, when one was made.
    """
    settings = state.settings
    alpha, beta = settings.voter_concentration, settings.item_concentration
    t = snapshot.time
    true_fit = truth_parameters(truth, snapshot)
    true_roles = truth.roles_at(t)[snapshot.members]
    warm = warm_parameters(state, snapshot)
    record: dict[str, Any] = {"time": t, "batch": state.batches}
    fits: dict[str, Fit] = {"warm": warm, "truth": true_fit}
    cold_value: Fit | None = None
    if cold:
        if cold_cache is not None and t in cold_cache:
            reference = cold_cache[t]
        else:
            raw = cold_fit(
                snapshot,
                settings.n_groups,
                settings.n_blocks,
                seed=seed,
                voter_concentration=alpha,
                item_concentration=beta,
            )
            reference = Cold(raw, raw)
            if polish_cold:
                polished = polish(
                    snapshot,
                    raw,
                    voter_concentration=alpha,
                    item_concentration=beta,
                    iterations=5000,
                    tolerance=1e-10,
                )
                reference = Cold(raw, polished.fit, polished.iterations, polished.converged)
            if cold_cache is not None:
                cold_cache[t] = reference
        cold_value = reference.reference
        fits["cold"] = cold_value
        if reference.reference is not reference.raw:
            fits["coldraw"] = reference.raw
            record["cold_polish_iterations"] = reference.polish_iterations
            record["cold_polish_converged"] = reference.polish_converged
        record["cold_seconds"] = reference.raw.seconds
    matching_warm: Matching | None = None
    # A member without a shown cell is read by its prior alone: the errors on the members
    # and their roles are read on the members with at least one shown cell.
    active = snapshot.shown.any(axis=1)
    record["members_with_cells"] = int(active.sum())
    for name, fit in fits.items():
        value = evaluate(snapshot, fit, voter_concentration=alpha, item_concentration=beta)
        cells = max(value.n_cells, 1)
        record["cells"] = value.n_cells
        record[f"objective_{name}"] = value.objective
        record[f"objective_per_cell_{name}"] = value.objective / cells
        record[f"log_likelihood_per_cell_{name}"] = value.log_likelihood / cells
        if fit.tables.shape != true_fit.tables.shape:
            continue
        found, matching = errors(
            fit.tables,
            fit.voter_memberships[active],
            fit.item_memberships,
            value.role_by_block[active],
            true_fit.tables,
            true_fit.voter_memberships[active],
            true_fit.item_memberships,
            true_roles[active],
        )
        for key, number in asdict(found).items():
            record[f"{key}_{name}"] = number
        if name == "warm":
            matching_warm = matching
    if matching_warm is None:  # shapes differ (S5, S6): nothing to match
        matching_warm = Matching(
            tuple(range(settings.n_groups)), tuple(range(settings.n_blocks)), float("nan")
        )
    if cold_value is not None:
        record.update(zero_record(warm, cold_value, snapshot))
    record["label_switch"] = int(
        previous is not None
        and (previous.groups != matching_warm.groups or previous.blocks != matching_warm.blocks)
    )
    return record, matching_warm, cold_value
