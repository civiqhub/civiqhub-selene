# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""A demonstration of the bench on the stationary scenario S0: not a result of the study.

One week of a Project (Q = L = 3), started from the engine's fit of the first two days,
then followed hour by hour by three online estimators on the same events: Algorithm 3 with
stored contributions, Algorithm 3 with recomputed contributions, and the exact incremental
EM. A cold refit of the engine at each day is the oracle. It shows what the bench records;
the protocol of the experiments, written before their runs, is for the next pull request.

    python scripts/demo.py --out results/demo

Writes one JSON per estimator, ``summary.md`` and three figures.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from civiqhub_selene.viz import style
from selene_stream.align import match
from selene_stream.observe import Cold
from selene_stream.online import Settings
from selene_stream.references import Fit, cold_fit
from selene_stream.run import Plan, Run, run
from selene_stream.scenarios import SCENARIOS
from selene_stream.simulate import simulate
from selene_stream.world import Tables

VARIANTS = {
    "Algorithm 3, stored": Settings(n_groups=3, n_blocks=3),
    "Algorithm 3, recomputed": Settings(n_groups=3, n_blocks=3, contributions="recomputed"),
    "Exact incremental EM": Settings(n_groups=3, n_blocks=3, estep="exact"),
}
HORIZON, START, WIDTH, EVERY, WORLD_SEED = 168.0, 48.0, 1.0, 24.0, 1


def _setup() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": style.GRID,
            "axes.axisbelow": True,
            "font.size": 9,
            "axes.edgecolor": style.INK_MUTED,
            "axes.labelcolor": style.INK,
            "xtick.color": style.INK_MUTED,
            "ytick.color": style.INK_MUTED,
        }
    )


def _errors_figure(runs: dict[str, Run], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), layout="constrained")
    for position, (name, result) in enumerate(runs.items()):
        color = style.GROUP_COLORS[position]
        hours = result.column("time", of="checkpoints")
        gap = result.column("objective_per_cell_cold", of="checkpoints") - result.column(
            "objective_per_cell_warm", of="checkpoints"
        )
        axes[0].plot(hours, gap, marker="o", ms=3, color=color, label=name)
        axes[1].plot(
            hours, result.column("tables_warm", of="checkpoints"), marker="o", ms=3, color=color
        )
        regret = result.column("score_truth") - result.column("score")
        votes = np.cumsum(result.column("votes"))
        axes[2].plot(result.column("time"), np.cumsum(regret) / np.maximum(votes, 1), color=color)
    first = next(iter(runs.values()))
    axes[1].plot(
        first.column("time", of="checkpoints"),
        first.column("tables_cold", of="checkpoints"),
        ls="--",
        color=style.INK,
        label="cold refit",
    )
    axes[0].axhline(0.0, color=style.INK_MUTED, lw=0.8)
    axes[0].set(
        title="What being online costs", xlabel="hours", ylabel="J cold - J warm, per shown cell"
    )
    axes[1].set(title="Distance to the true tables", xlabel="hours", ylabel="mean total variation")
    axes[2].set(
        title="Prequential regret", xlabel="hours", ylabel="log-score of truth - warm, per vote"
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def _ternary(memberships: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = memberships[:, 1] + 0.5 * memberships[:, 2]
    y = np.sqrt(3.0) / 2.0 * memberships[:, 2]
    return x, y


def _simplex_figure(estimate: np.ndarray, true: np.ndarray, main: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8), layout="constrained")
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0], [0.0, 0.0]])
    jitter = np.random.default_rng(0).normal(0.0, 0.008, size=(true.shape[0], 2))
    for ax, memberships, title in (
        (axes[0], true, "True memberships"),
        (axes[1], estimate, "Online estimate (exact incremental EM)"),
    ):
        x, y = _ternary(memberships)
        if memberships is true:
            x, y = x + jitter[:, 0], y + jitter[:, 1]
        ax.plot(corners[:, 0], corners[:, 1], color=style.INK_MUTED, lw=0.8)
        for group in range(3):
            chosen = main == group
            ax.scatter(
                x[chosen],
                y[chosen],
                s=7,
                alpha=0.6,
                color=style.GROUP_COLORS[group],
                label=f"group {group + 1}",
            )
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def _load_figure(runs: dict[str, Run], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), layout="constrained")
    for position, (name, result) in enumerate(runs.items()):
        color = style.GROUP_COLORS[position]
        dashes = (0, (4, 2)) if "recomputed" in name else "-"
        axes[0].plot(
            result.column("time"),
            result.column("operations_events"),
            color=color,
            lw=0.8,
            ls=dashes,
            label=name,
        )
        axes[1].plot(result.column("time"), 1e3 * result.column("seconds"), color=color, lw=0.8)
    first = next(iter(runs.values()))
    axes[1].scatter(
        first.column("time", of="checkpoints")[1:],
        1e3 * first.column("cold_seconds", of="checkpoints")[1:],
        color=style.INK,
        s=14,
        label="cold refit",
    )
    axes[0].set(yscale="log", title="Operations of the event path, per batch", xlabel="hours")
    axes[1].set(yscale="log", title="Milliseconds per batch", xlabel="hours")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def _summary(runs: dict[str, Run], seconds: dict[str, float]) -> str:
    lines = [
        "# Demonstration on S0 (not a result of the study)",
        "",
        f"Scenario S0, Q = L = 3, {HORIZON:.0f} hours, start at {START:.0f} h, batches of "
        f"{WIDTH:.0f} h, checkpoints every {EVERY:.0f} h, world seed {WORLD_SEED}. "
        "Written by `scripts/demo.py`.",
        "",
        "| Estimator | J cold - J warm per cell, last | Tables TV warm / cold, last | "
        "Roles warm / cold / truth, last | Regret per vote | Zeros of phi, last | Seconds |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, result in runs.items():
        last = result.checkpoints[-1]
        regret = (result.column("score_truth") - result.column("score")).sum() / max(
            result.column("votes").sum(), 1
        )
        lines.append(
            f"| {name} | {last['objective_per_cell_cold'] - last['objective_per_cell_warm']:.4f} "
            f"| {last['tables_warm']:.3f} / {last['tables_cold']:.3f} "
            f"| {last['roles_warm']:.3f} / {last['roles_cold']:.3f} / {last['roles_truth']:.3f} "
            f"| {regret:.4f} | {result.batches[-1]['phi_zeros']} | {seconds[name]:.1f} |"
        )
    lines += [
        "",
        "Seconds: the online run, checkpoints included, cold refits excepted (they are shared).",
        "Roles: share of (member, block) pairs whose most likely role is the true one, on the",
        "members with at least one shown cell.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/demo"))
    arguments = parser.parse_args()
    out: Path = arguments.out
    out.mkdir(parents=True, exist_ok=True)
    _setup()
    world = SCENARIOS["S0"]()
    log, truth = simulate(world, HORIZON, seed=WORLD_SEED)
    first: Fit = cold_fit(log.snapshot(START), 3, 3, seed=0)
    cache: dict[float, Cold] = {}
    runs: dict[str, Run] = {}
    seconds: dict[str, float] = {}
    for name, settings in VARIANTS.items():
        plan = Plan(
            settings=settings,
            horizon=HORIZON,
            start_time=START,
            width=WIDTH,
            checkpoint_every=EVERY,
            world_seed=WORLD_SEED,
        )
        cold_before = sum(cold.raw.seconds for cold in cache.values())
        tic = time.perf_counter()
        runs[name] = run(plan, world, log=log, truth=truth, first_fit=first, cold_cache=cache)
        cold_spent = sum(cold.raw.seconds for cold in cache.values()) - cold_before
        seconds[name] = time.perf_counter() - tic - cold_spent
        slug = name.lower().replace(",", "").replace(" ", "_")
        runs[name].save(out / f"run_{slug}.json")
        print(f"{name}: {seconds[name]:.1f} s")
    _errors_figure(runs, out / "errors.png")
    _load_figure(runs, out / "load.png")
    # The simplex at the end, for the exact incremental EM, its groups named after the truth.
    final, last = runs["Exact incremental EM"].final, log.snapshot(HORIZON)
    members = np.array(final["members"])
    theta = np.array(final["voter_memberships"])
    tables = Tables(
        vote_rate=np.array(final["vote_rate"]),
        latent_mean=np.array(final["latent_mean"]),
        latent_spread=np.array(final["latent_spread"]),
    )
    items = np.array(final["items"])
    matching = match(
        tables,
        np.array(final["item_memberships"]),
        truth.tables.at(HORIZON),
        truth.item_memberships[items],
    )
    active = last.shown.sum(axis=1) >= 5
    chosen = np.isin(members, last.members[active])
    true = truth.memberships_at(HORIZON)[members[chosen]]
    estimate = theta[chosen][:, list(matching.groups)]
    _simplex_figure(estimate, true, true.argmax(axis=1), out / "simplex.png")
    (out / "summary.md").write_text(_summary(runs, seconds))
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
