# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The local setpoint of the online estimator: exact EM run from the warm state.

The polished state of a snapshot is what the batch estimator reaches from where the online
one stands: the engine's exact EM, started from the warm parameters, on all the data seen.
It keeps the labels of the warm state, so it is compared to it without any matching. The
distance between the two, ``e_b = ||s_warm - s_pol||_1`` on the expected counts per shown
cell ``s = S_n / |Omega|``, is the algorithmic error of the online estimator.

EM near its fixed point contracts at the rate ``rho``, the largest fraction of missing
information (Dempster, Laird and Rubin 1977). When ``rho`` is close to 1, running EM to
convergence costs thousands of iterations; :func:`polish` runs a fixed budget, estimates
``rho`` by a log-linear fit of the increments, and extrapolates the limit by Aitken's
method, ``s_inf ~ s_T + (s_T - s_{T-1}) rho / (1 - rho)``.

The increments of a converged EM end on the floor of floating point (about 1e-13 here):
the fit of ``rho`` stops where they first fall under ``floor`` (1e-11 by default). When
fewer than ``min_window`` iterations of the window lie above the floor, the window is
moved back to the ``min_window`` iterations before the floor is reached, and the result
says so (``shifted``).
"""

from dataclasses import dataclass

import numpy as np

from civiqhub_selene.blocks._arrays import FloatArray
from civiqhub_selene.blocks.mixed import _expect, _profiles
from selene_stream.events import Snapshot
from selene_stream.references import Fit, one_hot_states
from selene_stream.responses import response_model
from selene_stream.world import Tables

__all__ = ["Polished", "decay_rate", "fit_window", "polish"]

_TINY = 1e-300


@dataclass(frozen=True, eq=False)
class Polished:
    """The result of :func:`polish`.

    Attributes:
        fit: The parameters after the last iteration.
        s_hat: Shape (Q, L, K + 1): expected counts per shown cell at those parameters.
        s_aitken: The same, extrapolated to the limit by Aitken's method.
        increments: ``||s_{t+1} - s_t||_1`` at each iteration.
        rho: Rate of EM, fitted on the increments of ``fit_from`` to the end.
        rho_late: The same on the last third of that window, for the check of stability.
        stable: ``1 - rho`` of the two fits agree within 25 %.
        objective: Log-likelihood plus log prior at the last parameters.
        objective_start: The same at the start.
        iterations: Iterations run.
        window: First and last (excluded) iteration of the fit of ``rho``.
        shifted: The window was moved back before the floor.
        converged: The relative change of the objective fell under ``tolerance``.
    """

    fit: Fit
    s_hat: FloatArray
    s_aitken: FloatArray
    increments: FloatArray
    rho: float
    rho_late: float
    stable: bool
    objective: float
    objective_start: float
    iterations: int
    window: tuple[int, int] = (0, 0)
    shifted: bool = False
    converged: bool = False

    @property
    def aitken_correction(self) -> float:
        """``||s_aitken - s_hat||_1``: how far the extrapolation moved the last state."""
        return float(np.abs(self.s_aitken - self.s_hat).sum())


def fit_window(
    increments: FloatArray, *, fit_from: int, floor: float, min_window: int
) -> tuple[int, int, bool]:
    """The window ``[start, stop)`` of the fit of ``rho``. See the module docstring."""
    stop = increments.size
    below = np.flatnonzero(increments[fit_from:] < floor)
    if below.size:
        stop = fit_from + int(below[0])
    start = min(fit_from, stop)
    shifted = stop - start < min_window
    if shifted:
        start = max(0, stop - min_window)
    return start, stop, shifted


def decay_rate(values: FloatArray) -> float:
    """``exp`` of the slope of ``log(values)`` against their index, by least squares."""
    positive = values > 0
    if positive.sum() < 3:
        return float("nan")
    index = np.flatnonzero(positive).astype(np.float64)
    slope = np.polyfit(index, np.log(values[positive]), 1)[0]
    return float(np.exp(slope))


def _normalised(weights: FloatArray) -> FloatArray:
    totals = weights.sum(axis=-1, keepdims=True)
    uniform = np.full_like(weights, 1.0 / weights.shape[-1])
    rows: FloatArray = np.divide(weights, totals, out=uniform, where=totals > 0)
    return rows


def polish(
    snapshot: Snapshot,
    start: Fit,
    *,
    voter_concentration: float = 1.2,
    item_concentration: float = 1.0,
    iterations: int = 300,
    fit_from: int = 100,
    tolerance: float = 0.0,
    floor: float = 1e-11,
    min_window: int = 30,
    response: str = "exact",
) -> Polished:
    """Run the engine's exact EM on ``snapshot`` from ``start``. See the module docstring.

    Args:
        snapshot: The data.
        start: Where EM starts (the warm parameters).
        voter_concentration: alpha.
        item_concentration: beta.
        iterations: The budget of iterations.
        fit_from: First iteration of the window on which ``rho`` is fitted; the window
            ends at the last iteration or at the floor, and its last third gives
            ``rho_late``.
        tolerance: Stop earlier when the relative change of the objective falls under it
            (0: run the whole budget).
        floor: Increments under it are floating-point noise, out of the fit.
        min_window: Fewest iterations in the window of the fit.
        response: The M step of the response model, ``"exact"`` (default) or
            ``"engine"`` (:mod:`selene_stream.responses`).
    """
    n_groups, n_blocks = start.tables.shape
    model = response_model(response)
    states = one_hot_states(snapshot.levels, snapshot.shown)
    shown = snapshot.shown
    n_cells = max(int(shown.sum()), 1)
    profiles = _profiles(n_groups, n_blocks)
    alpha, beta = voter_concentration, item_concentration
    theta, phi = start.voter_memberships.copy(), start.item_memberships.copy()
    params = start.tables.parameters()
    history: list[FloatArray] = []
    objective, previous_objective = -np.inf, -np.inf
    run = 0
    converged = False
    objective_start = float("nan")
    for run in range(1, iterations + 1):
        expectation = _expect(states, shown, theta, phi, model.log_probabilities(params), profiles)
        history.append(np.asarray(expectation.counts) / n_cells)
        objective = expectation.log_likelihood
        if alpha != 1.0:
            objective += (alpha - 1.0) * float(np.log(np.maximum(theta, _TINY)).sum())
        if beta != 1.0:
            objective += (beta - 1.0) * float(np.log(np.maximum(phi, _TINY)).sum())
        converged = tolerance > 0 and (
            abs(objective - previous_objective) <= tolerance * abs(objective)
        )
        if run == 1:
            objective_start = float(objective)
        if run == iterations or converged:
            break
        previous_objective = objective
        theta = _normalised(np.maximum(expectation.role_by_block.sum(axis=1) + alpha - 1.0, 0.0))
        phi = _normalised(np.maximum(expectation.item_mass + beta - 1.0, 0.0))
        params = model.update(expectation.counts, params)
    counts = np.array(history)
    increments = np.abs(np.diff(counts, axis=0)).sum(axis=(1, 2, 3))
    start_fit, stop_fit, shifted = fit_window(
        increments, fit_from=fit_from, floor=floor, min_window=min_window
    )
    window = increments[start_fit:stop_fit]
    rho = decay_rate(window)
    rho_late = decay_rate(window[2 * len(window) // 3 :])
    stable = bool(
        np.isfinite(rho)
        and np.isfinite(rho_late)
        and abs((1 - rho_late) - (1 - rho)) <= 0.25 * abs(1 - rho)
    )
    s_hat = counts[-1]
    s_aitken = s_hat.copy()
    if len(counts) >= 2 and np.isfinite(rho) and rho < 1:
        s_aitken = s_hat + (counts[-1] - counts[-2]) * rho / (1.0 - rho)
    tables = Tables(
        vote_rate=np.asarray(params.vote_rate, dtype=np.float64),
        latent_mean=np.asarray(params.latent_mean, dtype=np.float64),
        latent_spread=np.asarray(params.latent_spread, dtype=np.float64),
    )
    return Polished(
        fit=Fit(theta, phi, tables),
        s_hat=s_hat,
        s_aitken=s_aitken,
        increments=increments,
        rho=rho,
        rho_late=rho_late,
        stable=stable,
        objective=float(objective),
        objective_start=objective_start,
        iterations=run,
        window=(start_fit, stop_fit),
        shifted=shifted,
        converged=converged,
    )
