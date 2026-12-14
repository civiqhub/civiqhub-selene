# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""A response model whose M step is exact: the engine's ordinal probit, run to convergence.

The engine's :class:`~civiqhub_selene.blocks.responses.OrdinalProbit` updates the latent
opinion of each co-cluster (its mean and spread) by an inner expectation-maximisation that
restarts from the previous opinion and stops after ``max_inner_iterations`` steps (10) or
once the parameters move by less than 1e-8. That is a generalised M step: it raises the
objective without maximising it. Near the fixed point the outer changes fall under 1e-8, the
inner loop takes a single step per outer iteration, and the rate of the outer EM becomes
that of the inner one, not the fraction of missing information of the co-clustering
(Dempster, Laird and Rubin 1977), which is what the predictions of the protocol are about.

:class:`ExactOrdinalProbit` runs the same inner expectation-maximisation step (the engine's
truncated moments) until the opinion moves by less than ``tolerance``: the same stationary
points, an exact M step. The inner EM is slow (about 0.92 per step here), so its steps are
accelerated by SQUAREM (Varadhan and Roland 2008, scheme S3, one step length per
co-cluster), which keeps its fixed points; a cycle that leaves the domain falls back to two
plain steps. Where the spread sits on its floor and the votes are almost unanimous, the
likelihood of the mean is nearly flat and its maximiser may lie far away or at infinity:
there the loop stops after ``max_steps`` steps. The result is kept only if the probit
log-likelihood of the counts is at least that of the engine's own update; otherwise the
engine's update is returned. So the M step is never worse than the engine's, and it is
exact wherever the maximiser exists. The vote rates are the engine's (closed form); the
thresholds stay fixed, as in every experiment of the study.
"""

from dataclasses import dataclass

import numpy as np

from civiqhub_selene.blocks._arrays import FloatArray
from civiqhub_selene.blocks._numerics import _NO_VOTE, truncated_moments_by_scale
from civiqhub_selene.blocks.responses import (
    _EMPTY_COCLUSTER,
    OrdinalProbit,
    OrdinalProbitParameters,
    _by_scale,
    _vote_rates,
)

__all__ = ["ExactOrdinalProbit", "response_model"]


@dataclass(frozen=True)
class ExactOrdinalProbit(OrdinalProbit):
    """The engine's ordinal probit, its inner EM on the opinion run until it stops moving.

    Attributes:
        tolerance: Largest change of a latent mean or spread at which the M step stops.
        max_steps: Most inner steps in one M step (a bound for the nearly flat cases).
    """

    tolerance: float = 1e-13
    max_steps: int = 300

    def update(
        self, counts: FloatArray, previous: OrdinalProbitParameters
    ) -> OrdinalProbitParameters:
        """The update of the engine, with the inner loop run to ``tolerance``."""
        if self._is_estimated:
            raise ValueError("the exact M step keeps the thresholds fixed")
        by_scale = _by_scale(counts)
        bounds, possible = previous._grid
        long = previous._long_scales
        estimable = by_scale[:, :, long, 1:].sum(axis=-1).sum(axis=-1) > _EMPTY_COCLUSTER
        votes = by_scale[..., 1:]
        n_votes = votes.sum(axis=-1).sum(axis=-1)
        has_votes = n_votes > _NO_VOTE
        safe_n = np.where(has_votes, n_votes, 1.0)
        floor = self.min_spread * previous.spread_unit
        fixed = previous.spread_unit

        def step(mean: FloatArray, spread: FloatArray) -> tuple[FloatArray, FloatArray]:
            first, second = truncated_moments_by_scale(mean, spread, bounds, possible)
            new_mean = (votes * first).sum(axis=-1).sum(axis=-1) / safe_n
            variance = (votes * second).sum(axis=-1).sum(axis=-1) / safe_n - new_mean**2
            new_spread = np.where(estimable, np.sqrt(np.maximum(variance, floor**2)), fixed)
            return np.where(has_votes, new_mean, mean), np.where(has_votes, new_spread, spread)

        mean = np.asarray(previous.latent_mean, dtype=np.float64).copy()
        spread = np.asarray(previous.latent_spread, dtype=np.float64).copy()
        steps = 0
        while steps < self.max_steps:
            mean1, spread1 = step(mean, spread)
            r_mean, r_spread = mean1 - mean, spread1 - spread
            if max(float(np.max(np.abs(r_mean))), float(np.max(np.abs(r_spread)))) < (
                self.tolerance
            ):
                mean, spread = mean1, spread1
                break
            mean2, spread2 = step(mean1, spread1)
            v_mean = mean2 - 2 * mean1 + mean
            v_spread = spread2 - 2 * spread1 + spread
            r_norm = np.sqrt(r_mean**2 + r_spread**2)
            v_norm = np.sqrt(v_mean**2 + v_spread**2)
            alpha = np.where(v_norm > 0, -r_norm / np.where(v_norm > 0, v_norm, 1.0), -1.0)
            alpha = np.minimum(alpha, -1.0)
            jump_mean = mean - 2 * alpha * r_mean + alpha**2 * v_mean
            jump_spread = spread - 2 * alpha * r_spread + alpha**2 * v_spread
            jump_spread = np.where(estimable, np.maximum(jump_spread, floor), fixed)
            steps += 2
            if np.all(np.isfinite(jump_mean)) and np.all(np.isfinite(jump_spread)):
                mean, spread = step(jump_mean, jump_spread)
                steps += 1
                if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(spread))):
                    mean, spread = mean2, spread2
            else:
                mean, spread = mean2, spread2
        vote_rate = _vote_rates(
            by_scale, previous.vote_rate, self.min_probability, self.shared_vote_rate
        )
        candidate = OrdinalProbitParameters(
            vote_rate,
            mean,
            spread,
            previous.thresholds_by_scale,
            spread_unit=previous.spread_unit,
        )
        engine = super().update(counts, previous)
        if not np.all(np.isfinite(mean)) or self._fit(counts, candidate) < self._fit(
            counts, engine
        ):
            return engine
        return candidate

    def _fit(self, counts: FloatArray, params: OrdinalProbitParameters) -> float:
        """The log-likelihood of the counts of states under ``params``."""
        return float((counts * self.log_probabilities(params)).sum())


def response_model(kind: str) -> OrdinalProbit:
    """``"engine"``: the engine's probit (a generalised M step); ``"exact"``: an exact one."""
    if kind == "engine":
        return OrdinalProbit()
    if kind == "exact":
        return ExactOrdinalProbit()
    raise ValueError(f"unknown response model {kind!r}")
