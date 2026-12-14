# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""One run of the study: a world, an estimator, a stream of batches, and what is recorded.

A run (:func:`run`):

1. simulates the world up to the horizon, unless an event log is given (the same log can
   then feed several estimators, which separates the noise of the sweeps from that of
   the events);
2. takes the snapshot of the table at ``start_time`` and fits it, cold (the engine's exact
   EM) or from a uniform start; loads that fit in the online state and settles it
   (Algorithm 1 of the note on that table);
3. applies the batches of width ``width`` one after the other (Algorithm 3), recording the
   cheap measures at every batch and the costly ones every ``checkpoint_every`` hours (or
   at ``checkpoint_times``); every ``polish_every`` batches, it also polishes the warm
   state into its local setpoint (:func:`selene_stream.observe.setpoint_record`).

At every batch, the record also holds the share of the cells of the members visited,
``f_b`` (``visited_share``), whether the batch ended with a pass and, if asked, the
matching of the warm state to the truth and the split of the change of the free energy into
the part of the new data and the part of the algorithm (exact E step).

Nothing in the estimator reads the truth; only the recorder does.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from selene_stream.align import Matching
from selene_stream.events import EventLog, Kind
from selene_stream.observe import (
    Cold,
    _truth_scores,
    batch_record,
    checkpoint_record,
    label_record,
    level_scores,
    setpoint_record,
    shared_tables,
)
from selene_stream.online import OnlineMixedMembership, Settings
from selene_stream.references import Fit, cold_fit
from selene_stream.simulate import Truth, simulate
from selene_stream.world import World

__all__ = ["Plan", "Run", "run"]


@dataclass(frozen=True, kw_only=True)
class Plan:
    """What a run does.

    Attributes:
        settings: The online estimator.
        horizon: Hours simulated.
        start_time: The instant of the snapshot the run starts from.
        width: Hours per batch.
        checkpoint_every: Hours between two checkpoints; the start is one.
        cold: Refit the engine cold at each checkpoint (the oracle of the study).
        start: ``"cold"``: the engine's fit of the first snapshot; ``"uniform"``: random
            memberships near uniform.
        settle_iterations: Passes of the settling on the first snapshot.
        settle_burn_in: Of which with step 1.
        world_seed: Seed of the simulation.
        seed: Seed of the estimator (sweeps and uniform start).
        checkpoint_times: Instants of the checkpoints after the start, in place of
            ``checkpoint_every``.
        polish_every: Batches between two polished setpoints; ``None`` for none.
        polish_from: No setpoint before this instant.
        polish_iterations: Iterations of EM per setpoint.
        polish_fit_from: First iteration of the fit of ``rho``.
        full_polish_batches: Batches whose setpoint is also polished to convergence.
        full_polish_budget: Most iterations of that control.
        track_labels: Match the warm state to the truth at every batch.
        track_free_energy: Split the change of the free energy at every batch (exact E
            step only).
        polish_cold: The cold reference of a checkpoint is the engine's refit polished
            by exact EM (:class:`selene_stream.observe.Cold`).
    """

    settings: Settings
    horizon: float = 336.0
    start_time: float = 48.0
    width: float = 1.0
    checkpoint_every: float = 24.0
    cold: bool = True
    start: Literal["cold", "uniform"] = "cold"
    settle_iterations: int = 60
    settle_burn_in: int = 20
    world_seed: int = 0
    seed: int = 0
    checkpoint_times: tuple[float, ...] | None = None
    polish_every: int | None = None
    polish_from: float = 0.0
    polish_iterations: int = 300
    polish_fit_from: int = 100
    full_polish_batches: tuple[int, ...] = ()
    full_polish_budget: int = 5000
    track_labels: bool = False
    track_free_energy: bool = False
    polish_cold: bool = False


@dataclass
class Run:
    """The records of a run: per batch, per checkpoint, per setpoint, the final state.

    ``final`` holds what the estimator ends with: the members present and their
    memberships, the propositions opened and theirs, and the response tables.
    """

    plan: dict[str, Any]
    batches: list[dict[str, Any]] = field(default_factory=list)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    final: dict[str, Any] = field(default_factory=dict)
    setpoints: list[dict[str, Any]] = field(default_factory=list)

    def column(
        self,
        name: str,
        *,
        of: Literal["batches", "checkpoints", "setpoints"] = "batches",
    ) -> Any:
        """One measure through the run, as an array."""
        rows = {
            "batches": self.batches,
            "checkpoints": self.checkpoints,
            "setpoints": self.setpoints,
        }[of]
        return np.array([row.get(name, np.nan) for row in rows], dtype=np.float64)

    def save(self, path: Path) -> None:
        """Write the run as JSON."""
        text = json.dumps(asdict(self), default=_plain, separators=(",", ":"))
        path.write_text(text + "\n")

    @classmethod
    def load(cls, path: Path) -> "Run":
        """Read a run written by :meth:`save`."""
        data = json.loads(path.read_text())
        return cls(
            data["plan"],
            data["batches"],
            data["checkpoints"],
            data.get("final", {}),
            data.get("setpoints", []),
        )


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON: {type(value).__name__}")


def _describe(plan: Plan, world: World | None) -> dict[str, Any]:
    described = asdict(plan)
    described["settings"] = asdict(plan.settings)
    if world is not None:
        described["world_shape"] = list(world.shape)
    return described


def run(
    plan: Plan,
    world: World | None = None,
    *,
    log: EventLog | None = None,
    truth: Truth | None = None,
    first_fit: Fit | None = None,
    cold_cache: dict[float, Cold] | None = None,
) -> Run:
    """Run ``plan`` on ``world``, or on a log and truth simulated beforehand.

    Args:
        plan: What to run.
        world: The world to simulate; not needed when ``log`` and ``truth`` are given.
        log: Events simulated beforehand.
        truth: Their truth.
        first_fit: The fit of the first snapshot, when it is already at hand (it does not
            depend on the estimator: runs that share a log can share it).
        cold_cache: Cold references by instant, filled and read by the checkpoints: runs that
            share a log, a seed and a plan of checkpoints can share it.
    """
    if log is None or truth is None:
        if world is None:
            raise ValueError("give a world, or a log and its truth")
        log, truth = simulate(world, plan.horizon, seed=plan.world_seed)
    settings = plan.settings
    result = Run(_describe(plan, world))
    state = OnlineMixedMembership(settings, seed=plan.seed)
    snapshot = log.snapshot(plan.start_time)
    if first_fit is None:
        if plan.start == "cold":
            first_fit = cold_fit(
                snapshot,
                settings.n_groups,
                settings.n_blocks,
                seed=plan.seed,
                voter_concentration=settings.voter_concentration,
                item_concentration=settings.item_concentration,
            )
        else:
            start = OnlineMixedMembership.uniform_start(snapshot, settings, seed=plan.seed)
            state.start(snapshot, start)
    if first_fit is not None:
        state.start(snapshot, first_fit.start())
    state.settle(iterations=plan.settle_iterations, burn_in=plan.settle_burn_in)
    state.operations = 0
    matching: Matching | None = None
    record, matching, _ = checkpoint_record(
        state,
        snapshot,
        truth,
        cold=plan.cold,
        seed=plan.seed,
        previous=matching,
        cold_cache=cold_cache,
        polish_cold=plan.polish_cold,
    )
    result.checkpoints.append(record)
    if plan.checkpoint_times is not None:
        pending = sorted(t for t in plan.checkpoint_times if t > plan.start_time)
    else:
        pending = []
        t = plan.start_time + plan.checkpoint_every
        while t <= log.horizon + 1e-9:
            pending.append(t)
            t += plan.checkpoint_every
    exact = settings.estep == "exact"
    tracking = plan.track_free_energy and exact
    labels = label_record(state, truth, plan.start_time) if plan.track_labels else None
    for batch in log.batches(plan.width, start=plan.start_time):
        votes = batch.of_kind(Kind.VOTE)
        members, items, levels = batch.member[votes], batch.item[votes], batch.level[votes]
        scores = level_scores(state, members, items, levels)
        truth_scores = _truth_scores(truth, batch.end, members, items, levels)
        before = shared_tables(state)
        energy_before = state.free_energy() if tracking else float("nan")
        events_before, pass_before = state.event_operations, state.pass_operations
        tic = time.perf_counter()
        touched = state.apply(batch, track_free_energy=tracking)
        seconds = time.perf_counter() - tic
        record = batch_record(
            state,
            batch,
            before=before,
            scores=scores,
            truth_scores=truth_scores,
            operations=(
                state.event_operations - events_before,
                state.pass_operations - pass_before,
            ),
            seconds=seconds,
        )
        visited = sum(len(state.member_cells[row]) for row in touched.tolist())
        record["visited_share"] = visited / max(state.n_cells, 1)
        record["pass"] = bool(settings.pass_every) and (
            state.batches % int(settings.pass_every or 1) == 0
        )
        if tracking:
            record["free_energy_before"] = energy_before
            record["free_energy_after_events"] = state.free_energy_after_events
        if plan.track_labels:
            found = label_record(state, truth, batch.end)
            record["label_groups"] = list(found.groups)
            record["label_blocks"] = list(found.blocks)
            record["label_change"] = labels is not None and (
                found.groups != labels.groups or found.blocks != labels.blocks
            )
            labels = found
        result.batches.append(record)
        if (
            plan.polish_every
            and state.batches % plan.polish_every == 0
            and batch.end >= plan.polish_from - 1e-9
        ):
            snapshot = log.snapshot(min(batch.end, log.horizon))
            point = setpoint_record(
                state,
                snapshot,
                iterations=plan.polish_iterations,
                fit_from=plan.polish_fit_from,
                full_budget=(
                    plan.full_polish_budget if state.batches in plan.full_polish_batches else None
                ),
            )
            found = labels if labels is not None else label_record(state, truth, batch.end)
            point["label_groups"] = list(found.groups)
            point["label_blocks"] = list(found.blocks)
            result.setpoints.append(point)
        if pending and batch.end >= pending[0] - 1e-9:
            snapshot = log.snapshot(min(batch.end, log.horizon))
            record, matching, _ = checkpoint_record(
                state,
                snapshot,
                truth,
                cold=plan.cold,
                seed=plan.seed + state.batches,
                previous=matching,
                cold_cache=cold_cache,
                polish_cold=plan.polish_cold,
            )
            result.checkpoints.append(record)
            while pending and batch.end >= pending[0] - 1e-9:
                pending.pop(0)
    assert state.response is not None
    present, opened = state.present_members, state.opened_items
    result.final = {
        "members": present.tolist(),
        "voter_memberships": state.theta.data[present].tolist(),
        "items": opened.tolist(),
        "item_memberships": state.phi.data[opened].tolist(),
        "vote_rate": np.asarray(state.response.vote_rate).tolist(),
        "latent_mean": np.asarray(state.response.latent_mean).tolist(),
        "latent_spread": np.asarray(state.response.latent_spread).tolist(),
    }
    return result
