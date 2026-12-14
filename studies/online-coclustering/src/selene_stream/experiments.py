# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The experiments of PROTOCOL.md, as jobs.

Every estimator and every polish of the experiments uses the exact M step of the response
model (:mod:`selene_stream.responses`), which the predictions assume; the cold refits are
the engine's, unchanged.

A job is a dict of plain values; :func:`execute` runs it and writes its raw records as JSON
in a directory of its own. ``scripts/experiments.py`` runs the jobs of an experiment in
parallel, and ``scripts/report.py`` reads the raw records and computes the verdicts.

- **E2** (P1, P2a, P6): a fixed table drawn from the tables of S0; the visits are imposed
  from outside (:mod:`selene_stream.fixed`). One job per seed and exposure level.
- **E3a** (P1, P4, P5): the stream S0, three variants, ``beta`` in {1, 1.2}, cold refits at
  every checkpoint, polished by exact EM. One job per seed and ``beta``; the variants share
  the log and the cold refits.
- **E3b** (P2b): the stream S0, ``beta = 1.2``, the pass period R in {5, 20}, EXACT and
  A3-stored, a polished setpoint every 6 batches, and the same table frozen at the end and
  replayed with the visits of the stream (the fixed-table rate of the stream). An
  exploratory arm runs A3-stored with the engine's generalised M step. One job per seed
  and R.
- **E4** (P3): S0 and the drift S1 at three speeds, A3 with a floor on the member step.
  One job per seed and drift; the floors share the log.
- **E7** (P7): an arrival phase, members at random or sorted by group, EXACT and
  A3-stored. One job per seed and order.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

from civiqhub_selene.blocks._arrays import FloatArray, IntArray
from selene_stream.align import match
from selene_stream.events import EventLog, Snapshot
from selene_stream.fixed import fixed_table, follow, visit_plan
from selene_stream.observe import Cold
from selene_stream.online import OnlineMixedMembership, Settings, Start
from selene_stream.polish import decay_rate, polish
from selene_stream.references import Fit, cold_fit, truth_parameters, warm_parameters
from selene_stream.run import Plan, run
from selene_stream.scenarios import arrival_phase, drift, stationary
from selene_stream.simulate import simulate
from selene_stream.world import Tables

__all__ = ["SEEDS", "execute", "jobs", "kappa_bounds", "kappa_fit"]

SEEDS = tuple(range(10))
"""The seeds of every confirmatory claim (K = 10)."""

ALPHA = 1.2
SHAPE = (3, 3)

E2_MEMBERS, E2_ITEMS, E2_PER_BATCH = 400, 60, 40
E2_LEVELS = (5, 10, 20, 40)
E2_BASE_LEVEL = 10
E2_STOP = 1e-10
E2_CAP_EXACT = 15000
E2_CAP_SAMPLED = 2000
E2_ENERGY_BATCHES = 60

STREAM_HORIZON, STREAM_START = 216.0, 48.0
STREAM_VARIANTS = ("exact", "stored", "recomputed")
E3B_POLISH_EVERY = 6
E4_SHARES = (0.0, 0.2, 0.5, 1.0)
E4_FLOORS = (0.0, 0.02, 0.05, 0.1, 0.2)
E4_DRIFT_START = 132.0
E4_POLISH_EVERY = 12
E7_START, E7_CHECK = 24.0, 150.0
FULL_POLISH = {
    "E3b": (36, 72, 108, 144, 168),
    "E4": (96, 120, 144, 156, 168),
    "E7": (36, 72, 108, 126, 162),
}
"""Batches of the control of the Aitken extrapolation, on seed 0 of each configuration."""


def jobs(experiment: str, seeds: tuple[int, ...] = SEEDS) -> list[dict[str, Any]]:
    """The jobs of ``experiment`` (E2, E3a, E3b, E4 or E7) on ``seeds``."""
    if experiment == "E2":
        return [{"experiment": "E2", "seed": s, "cells": c} for s in seeds for c in E2_LEVELS]
    if experiment == "E3a":
        return [{"experiment": "E3a", "seed": s, "beta": b} for s in seeds for b in (1.0, 1.2)]
    if experiment == "E3b":
        return [{"experiment": "E3b", "seed": s, "pass_every": r} for s in seeds for r in (5, 20)]
    if experiment == "E4":
        return [{"experiment": "E4", "seed": s, "share": h} for s in seeds for h in E4_SHARES]
    if experiment == "E7":
        return [{"experiment": "E7", "seed": s, "sorted": o} for s in seeds for o in (False, True)]
    raise ValueError(f"unknown experiment {experiment}")


def job_name(job: dict[str, Any]) -> str:
    """A file name for the job."""
    parts = [f"{key}-{value}" for key, value in job.items() if key != "experiment"]
    return "_".join(parts)


def execute(job: dict[str, Any], directory: Path) -> Path:
    """Run ``job`` and write its records in ``directory / job_name(job)``. Returns it."""
    target = directory / job_name(job)
    target.mkdir(parents=True, exist_ok=True)
    runner = {
        "E2": _e2,
        "E3a": _e3a,
        "E3b": _e3b,
        "E4": _e4,
        "E7": _e7,
    }[job["experiment"]]
    runner(job, target)
    (target / "job.json").write_text(json.dumps(job) + "\n")
    return target


# Rates -------------------------------------------------------------------------------------


def kappa_bounds(rho: float, share: float, pass_every: int) -> tuple[float, float]:
    """``(kappa_low, kappa_high)`` of prediction P2a."""
    low = (rho * (1.0 - share * (1.0 - rho)) ** (pass_every - 1)) ** (1.0 / pass_every)
    high = rho ** (1.0 / pass_every)
    return float(low), float(high)


def kappa_fit(s_hat: FloatArray, passes: np.ndarray, pass_every: int) -> dict[str, float]:
    """The contraction rate of a trace on a fixed table, from the first pass on.

    ``kappa`` is ``exp`` of the slope of ``log ||s_b - s_{b-1}||_1`` against ``b`` (the
    measure of P2a); ``kappa_period`` is the rate of the sums of the increments over each
    period of ``pass_every`` batches, to the power ``1 / pass_every`` (a check that the
    saw-tooth of the passes does not bias the first).
    """
    increments = np.abs(np.diff(s_hat, axis=0)).sum(axis=(1, 2, 3))
    first = int(np.flatnonzero(passes)[0]) if passes.any() else 0
    window = increments[first:]
    sums = window[: (window.size // pass_every) * pass_every].reshape(-1, pass_every).sum(axis=1)
    period = decay_rate(sums)
    return {
        "kappa": decay_rate(window),
        "kappa_period": period ** (1.0 / pass_every) if np.isfinite(period) else float("nan"),
        "first_pass": first,
        "batches": int(increments.size),
        "last_increment": float(increments[-1]) if increments.size else float("nan"),
    }


def _plateau_fit(s_hat: FloatArray, passes: np.ndarray, pass_every: int) -> dict[str, float]:
    """For a sampled E step: the rate of the period sums until they reach their noise floor."""
    increments = np.abs(np.diff(s_hat, axis=0)).sum(axis=(1, 2, 3))
    first = int(np.flatnonzero(passes)[0]) if passes.any() else 0
    window = increments[first:]
    sums = window[: (window.size // pass_every) * pass_every].reshape(-1, pass_every).sum(axis=1)
    if sums.size < 8:
        return {"kappa_period": float("nan"), "plateau": float("nan"), "periods": 0}
    plateau = float(np.median(sums[-(sums.size // 4) :]))
    above = np.flatnonzero(sums < 3 * plateau)
    end = int(above[0]) if above.size else sums.size
    rate = decay_rate(sums[: max(end, 3)])
    return {
        "kappa_period": rate ** (1.0 / pass_every) if np.isfinite(rate) else float("nan"),
        "plateau": plateau,
        "periods": end,
    }


# E2 ----------------------------------------------------------------------------------------


def _tables() -> Tables:
    return stationary().tables.at(0.0)


def _perturbed(
    snapshot: Snapshot,
    fit: Fit,
    settings: Settings,
    *,
    seed: int,
    mix: float = 0.5,
) -> OnlineMixedMembership:
    """A state on ``snapshot`` started at ``fit`` mixed with uniform memberships, then one pass."""
    n_groups, n_blocks = settings.n_groups, settings.n_blocks
    theta = (1 - mix) * fit.voter_memberships + mix / n_groups
    phi = (1 - mix) * fit.item_memberships + mix / n_blocks
    state = OnlineMixedMembership(settings, seed=seed)
    state.start(snapshot, Start(theta, phi, fit.tables.parameters()))
    state.visit(state.present_members, sweeps=1, step=1.0)
    state.refresh()
    return state


def _e2_settings(estep: str, pass_every: int) -> Settings:
    return Settings(
        n_groups=SHAPE[0],
        n_blocks=SHAPE[1],
        voter_concentration=ALPHA,
        item_concentration=1.2,
        estep="exact" if estep == "exact" else "sampled",
        pass_every=pass_every,
        response="exact",
    )


def _e2(job: dict[str, Any], target: Path) -> None:
    seed, cells = int(job["seed"]), int(job["cells"])
    table = fixed_table(
        _tables(),
        n_members=E2_MEMBERS,
        n_items=E2_ITEMS,
        cells_per_member=cells,
        seed=seed,
    )
    snapshot = table.snapshot
    cold = cold_fit(snapshot, *SHAPE, seed=seed, voter_concentration=ALPHA, item_concentration=1.2)
    polished = polish(snapshot, cold, voter_concentration=ALPHA, item_concentration=1.2)
    # The same EM with the engine's generalised M step of the probit (exploratory).
    engine = polish(
        snapshot, cold, voter_concentration=ALPHA, item_concentration=1.2, response="engine"
    )
    out: dict[str, Any] = {
        "seed": seed,
        "cells": cells,
        "rho_engine": engine.rho,
        "rho_engine_late": engine.rho_late,
        "stable_engine": engine.stable,
        "rho": polished.rho,
        "rho_late": polished.rho_late,
        "stable": polished.stable,
        "window": list(polished.window),
        "shifted": polished.shifted,
        "cold_seconds": cold.seconds,
        "configs": [],
        "energy": [],
    }
    configs: list[tuple[int, str, str]] = [(5, "uniform", "exact")]
    if cells == E2_BASE_LEVEL:
        configs = [
            (r, activity, estep)
            for r in (5, 20)
            for activity in ("uniform", "zipf")
            for estep in ("exact", "sampled")
        ]
    for pass_every, activity, estep in configs:
        settings = _e2_settings(estep, pass_every)
        state = _perturbed(snapshot, cold, settings, seed=seed)
        exact = estep == "exact"
        plan = visit_plan(
            E2_MEMBERS,
            activity="uniform" if activity == "uniform" else "zipf",
            per_batch=E2_PER_BATCH,
            n_batches=E2_CAP_EXACT if exact else E2_CAP_SAMPLED,
            seed=seed + 1000,
        )
        trace = follow(state, plan, pass_every=pass_every, stop_below=E2_STOP if exact else None)
        share = float(np.nanmean(trace.visited_share))
        low, high = kappa_bounds(polished.rho, share, pass_every)
        record: dict[str, Any] = {
            "pass_every": pass_every,
            "activity": activity,
            "estep": estep,
            "f_bar": share,
            "kappa_low": low,
            "kappa_high": high,
        }
        if exact:
            fitted = kappa_fit(trace.s_hat, trace.passes, pass_every)
            record.update(fitted)
            record["reached"] = bool(fitted["batches"] < E2_CAP_EXACT)
            kappa = fitted["kappa"]
        else:
            fitted = _plateau_fit(trace.s_hat, trace.passes, pass_every)
            record.update(fitted)
            kappa = fitted["kappa_period"]
        record["r"] = (1 - kappa) / (1 - high)
        record["r_low"] = (1 - low) / (1 - high)
        out["configs"].append(record)
    if cells == E2_BASE_LEVEL:
        for order in range(3):
            settings = _e2_settings("exact", 5)
            state = _perturbed(snapshot, cold, settings, seed=seed)
            plan = visit_plan(
                E2_MEMBERS,
                activity="zipf",
                per_batch=E2_PER_BATCH,
                n_batches=E2_ENERGY_BATCHES,
                seed=seed + 2000 + order,
            )
            start = state.free_energy()
            trace = follow(state, plan, pass_every=5, track_free_energy=True, visit_one_by_one=True)
            energy = np.array([start, *trace.free_energy])
            change = np.diff(energy)
            relative = change / np.abs(energy[:-1])
            out["energy"].append(
                {
                    "order": order,
                    "steps": int(change.size),
                    "min_relative_change": float(np.min(relative)),
                    "decreases": int((relative < -1e-9).sum()),
                    "start": float(energy[0]),
                    "end": float(energy[-1]),
                }
            )
    (target / "e2.json").write_text(json.dumps(out) + "\n")


# Streams -----------------------------------------------------------------------------------


def _stream_settings(
    estep: str,
    *,
    beta: float,
    pass_every: int = 10,
    step_floor: float = 0.0,
    response: str = "exact",
) -> Settings:
    return Settings(
        n_groups=SHAPE[0],
        n_blocks=SHAPE[1],
        voter_concentration=ALPHA,
        item_concentration=beta,
        estep="exact" if estep == "exact" else "sampled",
        contributions="recomputed" if estep == "recomputed" else "stored",
        pass_every=pass_every,
        step_floor=step_floor,
        response="engine" if response == "engine" else "exact",
    )


def _first_fit(log: EventLog, start: float, beta: float, seed: int) -> Fit:
    return cold_fit(
        log.snapshot(start),
        *SHAPE,
        seed=seed,
        voter_concentration=ALPHA,
        item_concentration=beta,
    )


def _e3a(job: dict[str, Any], target: Path) -> None:
    seed, beta = int(job["seed"]), float(job["beta"])
    log, truth = simulate(stationary(), STREAM_HORIZON, seed=seed)
    first = _first_fit(log, STREAM_START, beta, seed)
    cache: dict[float, Cold] = {}
    for variant in STREAM_VARIANTS:
        plan = Plan(
            settings=_stream_settings(variant, beta=beta),
            horizon=STREAM_HORIZON,
            start_time=STREAM_START,
            checkpoint_every=24.0,
            cold=True,
            polish_cold=True,
            world_seed=seed,
            seed=seed,
            track_free_energy=variant == "exact",
        )
        run(plan, log=log, truth=truth, first_fit=first, cold_cache=cache).save(
            target / f"{variant}.json"
        )


def _replay(
    log: EventLog,
    final: dict[str, Any],
    *,
    pass_every: int,
    seed: int,
    since: float,
) -> dict[str, Any]:
    """The table of the stream frozen at its end, restarted from the final warm state mixed
    with uniform memberships, and visited by the members the stream touched after ``since``,
    in the order of the stream, over and over: the fixed-table rate of the stream."""
    snapshot = log.snapshot(log.horizon)
    row_of_member = {member: row for row, member in enumerate(final["members"])}
    row_of_item = {item: row for row, item in enumerate(final["items"])}
    theta = np.array(final["voter_memberships"])[[row_of_member[m] for m in snapshot.members]]
    phi = np.array(final["item_memberships"])[[row_of_item[j] for j in snapshot.items]]
    tables = Tables(
        vote_rate=np.array(final["vote_rate"]),
        latent_mean=np.array(final["latent_mean"]),
        latent_spread=np.array(final["latent_spread"]),
    )
    fit = Fit(theta, phi, tables)
    settings = _stream_settings("exact", beta=1.2, pass_every=pass_every)
    polished = polish(snapshot, fit, voter_concentration=ALPHA, item_concentration=1.2)
    state = _perturbed(snapshot, polished.fit, settings, seed=seed)
    visits: list[IntArray] = [
        batch.touched_members
        for batch in log.batches(1.0, start=since)
        if batch.touched_members.size
    ]
    plan = [visits[k % len(visits)] for k in range(E2_CAP_EXACT)]
    trace = follow(state, plan, pass_every=pass_every, stop_below=E2_STOP)
    share = float(np.nanmean(trace.visited_share))
    low, high = kappa_bounds(polished.rho, share, pass_every)
    fitted = kappa_fit(trace.s_hat, trace.passes, pass_every)
    return {
        "rho": polished.rho,
        "rho_late": polished.rho_late,
        "stable": polished.stable,
        "f_bar": share,
        "kappa_low": low,
        "kappa_high": high,
        "r": (1 - fitted["kappa"]) / (1 - high),
        "r_low": (1 - low) / (1 - high),
        "reached": bool(fitted["batches"] < E2_CAP_EXACT),
        **fitted,
    }


def _e3b(job: dict[str, Any], target: Path) -> None:
    seed, pass_every = int(job["seed"]), int(job["pass_every"])
    log, truth = simulate(stationary(), STREAM_HORIZON, seed=seed)
    first = _first_fit(log, STREAM_START, 1.2, seed)
    for variant in ("exact", "stored", "stored-engine"):
        plan = Plan(
            settings=_stream_settings(
                variant.split("-")[0],
                beta=1.2,
                pass_every=pass_every,
                response="engine" if variant.endswith("engine") else "exact",
            ),
            horizon=STREAM_HORIZON,
            start_time=STREAM_START,
            cold=False,
            checkpoint_times=(),
            world_seed=seed,
            seed=seed,
            polish_every=E3B_POLISH_EVERY,
            full_polish_batches=FULL_POLISH["E3b"] if seed == 0 else (),
            track_labels=True,
        )
        result = run(plan, log=log, truth=truth, first_fit=first)
        result.save(target / f"{variant}.json")
        if variant == "exact":
            middle = STREAM_START + (STREAM_HORIZON - STREAM_START) / 2
            replay = _replay(log, result.final, pass_every=pass_every, seed=seed, since=middle)
            (target / "replay.json").write_text(json.dumps(replay) + "\n")


def _e4(job: dict[str, Any], target: Path) -> None:
    seed, share = int(job["seed"]), float(job["share"])
    world = (
        stationary() if share == 0 else drift(share=share, start=E4_DRIFT_START, end=STREAM_HORIZON)
    )
    log, truth = simulate(world, STREAM_HORIZON, seed=seed)
    first = _first_fit(log, STREAM_START, 1.2, seed)
    for floor in E4_FLOORS:
        plan = Plan(
            settings=_stream_settings("stored", beta=1.2, step_floor=floor),
            horizon=STREAM_HORIZON,
            start_time=STREAM_START,
            cold=False,
            checkpoint_times=(STREAM_HORIZON,),
            world_seed=seed,
            seed=seed,
            polish_every=E4_POLISH_EVERY,
            polish_from=E4_DRIFT_START,
            full_polish_batches=FULL_POLISH["E4"] if seed == 0 else (),
        )
        run(plan, log=log, truth=truth, first_fit=first).save(target / f"floor-{floor}.json")


def _e7(job: dict[str, Any], target: Path) -> None:
    seed, ordered = int(job["seed"]), bool(job["sorted"])
    log, truth = simulate(arrival_phase(sorted_order=ordered), STREAM_HORIZON, seed=seed)
    first = _first_fit(log, E7_START, 1.2, seed)
    cache: dict[float, Cold] = {}
    for variant in ("exact", "stored"):
        plan = Plan(
            settings=_stream_settings(variant, beta=1.2),
            horizon=STREAM_HORIZON,
            start_time=E7_START,
            cold=True,
            polish_cold=True,
            checkpoint_times=(E7_CHECK,),
            world_seed=seed,
            seed=seed,
            polish_every=E3B_POLISH_EVERY,
            full_polish_batches=FULL_POLISH["E7"] if seed == 0 else (),
            track_labels=True,
        )
        run(plan, log=log, truth=truth, first_fit=first, cold_cache=cache).save(
            target / f"{variant}.json"
        )


def remeasure_p1(seed: int, beta: float, exact_run: Path | None = None) -> dict[str, Any]:
    """Deviation 1 of PROTOCOL.md: the algorithmic part of the change of F on the stream of
    E3a, measured again with the instrument that counts a member without cells at its
    arrival (:meth:`selene_stream.online.OnlineMixedMembership._extend`).

    The estimator is the one of the E3a job (EXACT, same seed, start and settling); with
    ``exact_run``, the record of that job, the final state is compared with it, to show
    that the instrument changed the bookkeeping of F and not the estimator.
    """
    log, _ = simulate(stationary(), STREAM_HORIZON, seed=seed)
    first = _first_fit(log, STREAM_START, beta, seed)
    plan = Plan(settings=_stream_settings("exact", beta=beta), seed=seed)
    state = OnlineMixedMembership(plan.settings, seed=plan.seed)
    state.start(log.snapshot(STREAM_START), first.start())
    state.settle(iterations=plan.settle_iterations, burn_in=plan.settle_burn_in)
    changes = []
    for batch in log.batches(plan.width, start=STREAM_START):
        state.apply(batch, track_free_energy=True)
        after = state.free_energy()
        changes.append((after - state.free_energy_after_events) / abs(after))
    record: dict[str, Any] = {
        "seed": seed,
        "beta": beta,
        "batches": len(changes),
        "decreases": int(sum(change < -1e-9 for change in changes)),
        "worst": float(min(changes)),
    }
    if exact_run is not None:
        final = json.loads(exact_run.read_text())["final"]
        members, items = np.array(final["members"]), np.array(final["items"])
        tables = Tables(final["vote_rate"], final["latent_mean"], final["latent_spread"])
        # The law of a cell, not the latent means: a co-cluster whose vote rate sits at its
        # floor has a latent mean that no vote constrains, and that moves with rounding.
        record["trajectory_gap"] = float(
            max(
                np.abs(state.theta.data[members] - np.array(final["voter_memberships"])).max(),
                np.abs(state.phi.data[items] - np.array(final["item_memberships"])).max(),
                np.abs(state.law - tables.state_probabilities()).max(),
            )
        )
    return record


def p5_weighted(seed: int, beta: float, job: Path) -> dict[str, Any]:
    """Added after the freeze, read by no verdict: the TV of P5 weighted by the mass of the
    co-clusters.

    The TV of P5 is the plain mean over the Q x L co-clusters. A co-cluster that holds
    almost no cell weighs as much as the others there, although the data barely constrain
    its table. Here each co-cluster weighs its expected number of shown cells under the
    truth, the sum over the shown cells (i, j) of ``theta*_iq phi*_jl``: the same weights for
    the warm states and the cold reference (``weighted``). ``weighted_own`` weighs each
    co-cluster by its mass under the fit itself, which gives no weight to a co-cluster the
    fit leaves empty. The matching is the one of P5.

    The cold reference of the last checkpoint is computed again as in the job (seed plus
    the batches done, polished by exact EM); its plain TV is returned next to the recorded
    one, which checks that the refit is reproduced. The warm states are the final states
    of ``job``.
    """
    log, truth = simulate(stationary(), STREAM_HORIZON, seed=seed)
    snapshot = log.snapshot(STREAM_HORIZON)
    true_fit = truth_parameters(truth, snapshot)
    weights = np.einsum(
        "ij,iq,jl->ql",
        snapshot.shown.astype(np.float64),
        true_fit.voter_memberships,
        true_fit.item_memberships,
    )
    weights = weights / weights.sum()
    true_laws = true_fit.tables.state_probabilities()
    runs = {name: json.loads((job / f"{name}.json").read_text()) for name in STREAM_VARIANTS}
    last = runs["exact"]["checkpoints"][-1]
    raw = cold_fit(
        snapshot,
        *SHAPE,
        seed=seed + int(last["batch"]),
        voter_concentration=ALPHA,
        item_concentration=beta,
    )
    fits = {
        "cold": polish(
            snapshot,
            raw,
            voter_concentration=ALPHA,
            item_concentration=beta,
            iterations=5000,
            tolerance=1e-10,
        ).fit
    }
    recorded = {"cold": float(last["tables_cold"])}
    for name, record in runs.items():
        final = record["final"]
        items = {int(item): k for k, item in enumerate(final["items"])}
        members = {int(member): k for k, member in enumerate(final["members"])}
        item_rows = np.array([items[int(item)] for item in snapshot.items], dtype=np.int64)
        member_rows = np.array(
            [members[int(member)] for member in snapshot.members], dtype=np.int64
        )
        fits[name] = Fit(
            voter_memberships=np.array(final["voter_memberships"])[member_rows],
            item_memberships=np.array(final["item_memberships"])[item_rows],
            tables=Tables(final["vote_rate"], final["latent_mean"], final["latent_spread"]),
        )
        recorded[name] = float(record["checkpoints"][-1]["tables_warm"])
    out: dict[str, Any] = {"seed": seed, "beta": beta, "weights": weights.tolist()}
    for name, fit in fits.items():
        matching = match(
            fit.tables, fit.item_memberships, true_fit.tables, true_fit.item_memberships
        )
        groups = np.array(matching.groups, dtype=np.int64)
        blocks = np.array(matching.blocks, dtype=np.int64)
        laws = fit.tables.state_probabilities()[groups][:, blocks]
        by_cell = 0.5 * np.abs(laws - true_laws).sum(axis=-1)
        own = np.einsum(
            "ij,iq,jl->ql",
            snapshot.shown.astype(np.float64),
            fit.voter_memberships,
            fit.item_memberships,
        )[groups][:, blocks]
        own = own / own.sum()
        out[name] = {
            "plain": float(by_cell.mean()),
            "plain_recorded": recorded[name],
            "weighted": float((weights * by_cell).sum()),
            "weighted_own": float((own * by_cell).sum()),
            "by_cocluster": by_cell.tolist(),
            "own_mass": own.tolist(),
        }
    return out


def coupled_transient(
    seed: int, pass_every: int, *, mix: float = 0.1, at: float | None = None
) -> dict[str, Any]:
    """Added after the freeze, read by no verdict: the rate at which the stream of E3b
    forgets a perturbation, measured without polishing (a control of P2b asked for by the
    authors of the predictions).

    The EXACT estimator of E3b runs to ``at`` (the middle of the stream by default). Two
    copies are restarted there from its warm state, one with its memberships mixed with
    uniform ones (weight ``mix``), as :func:`_perturbed` does; both then see the same
    batches. With the same data and the same visits, the gap of their tables
    ``||s_a - s_b||_1`` (``s`` = expected counts of each co-cluster and state over the shown
    cells, as for e) decays at the contraction rate of the stream. No polished setpoint and
    no plateau enter the measure. The rate per batch is the slope of the log of the gap,
    fitted from the end of the first period to the end of the stream, where the gap
    stays above 1e-10.
    """
    log, _ = simulate(stationary(), STREAM_HORIZON, seed=seed)
    first = _first_fit(log, STREAM_START, 1.2, seed)
    settings = _stream_settings("exact", beta=1.2, pass_every=pass_every)
    plan = Plan(settings=settings, seed=seed)
    state = OnlineMixedMembership(settings, seed=seed)
    state.start(log.snapshot(STREAM_START), first.start())
    state.settle(iterations=plan.settle_iterations, burn_in=plan.settle_burn_in)
    middle = STREAM_START + (STREAM_HORIZON - STREAM_START) / 2 if at is None else at
    batches = list(log.batches(plan.width, start=STREAM_START))
    for batch in batches:
        if batch.end <= middle + 1e-9:
            state.apply(batch)
    snapshot = log.snapshot(middle)
    warm = warm_parameters(state, snapshot)
    copies = [_perturbed(snapshot, warm, settings, seed=seed, mix=m) for m in (0.0, mix)]

    def shares(copy: OnlineMixedMembership) -> FloatArray:
        counts: FloatArray = np.asarray(copy.s_counts, dtype=np.float64)
        share: FloatArray = counts / counts.sum()
        return share

    gaps = [float(np.abs(shares(copies[0]) - shares(copies[1])).sum())]
    for batch in batches:
        if batch.end > middle + 1e-9:
            for copy in copies:
                copy.apply(batch)
            gaps.append(float(np.abs(shares(copies[0]) - shares(copies[1])).sum()))
    gap = np.array(gaps)
    steps = np.arange(gap.size)
    keep = (steps >= pass_every) & (gap > 1e-10)
    slope = float(np.polyfit(steps[keep], np.log(gap[keep]), 1)[0]) if keep.sum() > 2 else np.nan
    return {
        "seed": seed,
        "pass_every": pass_every,
        "mix": mix,
        "at": middle,
        "batches": int(gap.size - 1),
        "gap_start": float(gap[0]),
        "gap_end": float(gap[-1]),
        "kappa": float(np.exp(slope)),
        "gaps": gap.tolist(),
    }
