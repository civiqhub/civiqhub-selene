# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Run the grid of the protocol and write its results.

    python -m selene_compare.run --out results          # the full grid of PROTOCOL.md
    python -m selene_compare.run --quick --out /tmp/q   # a small grid, to check the pipeline
    python -m selene_compare.run --summarise results     # rewrite summary.md from runs.csv

Writes ``runs.csv`` (one row per collective and method, scores only, never a label per
voter), ``summary.md`` and ``versions.json``.
"""

import argparse
import csv
import json
import math
import platform
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

import civiqhub_selene
from selene_compare import __version__
from selene_compare.generators import GENERATORS, Collective, draw
from selene_compare.methods import (
    PRIMARY,
    BlockFit,
    block_model,
    fit_block_model,
    fit_hdbscan,
    hdbscan_grid,
)
from selene_compare.metrics import NOISE_CONVENTIONS, agreement, n_clusters, noise_share
from selene_compare.prediction import hold_out_cells, partition_log_probability
from selene_compare.stability import subsample_stability

__all__ = ["Task", "load_rows", "main", "run_task", "sensitivity", "summarise"]

BLOCK_MODEL = "block_model"


@dataclass(frozen=True)
class Task:
    """One collective of the grid and how much work to do on it."""

    generator: str
    n_voters: int
    n_items: int
    seed: int
    stability_pairs: int = 5
    groups: tuple[int, ...] = (1, 2, 3, 4, 5)
    blocks: tuple[int, ...] = (1, 2, 3)


def _scores(collective: Collective, labels: np.ndarray) -> dict[str, Any]:
    row: dict[str, Any] = {"n_clusters": n_clusters(labels), "noise_share": noise_share(labels)}
    for convention in NOISE_CONVENTIONS:
        if collective.truth is None:
            ari = ami = coverage = math.nan
        else:
            ari, ami, coverage = agreement(collective.truth, labels, convention)
        row[f"ari_{convention}"] = ari
        row[f"ami_{convention}"] = ami
        if convention == "clustered_only":
            row["coverage"] = coverage
    return row


def run_task(task: Task) -> list[dict[str, Any]]:
    """Every method on one collective: scores, stability and prediction."""
    collective = draw(task.generator, task.n_voters, task.n_items, task.seed)
    votes = collective.votes
    held_out = hold_out_cells(votes, 0.1, seed=task.seed)
    train = votes.hold_out(held_out)
    baseline = float(
        np.mean(
            partition_log_probability(
                train, -np.ones(votes.levels.shape[0], dtype=np.int64), held_out
            )
        )
    )
    common = {
        "generator": task.generator,
        "seed": task.seed,
        "n_voters": task.n_voters,
        "n_items": task.n_items,
        "fingerprint": votes.fingerprint(),
        "true_groups": collective.n_true_groups if collective.truth is not None else 0,
        "baseline_loglik": baseline,
    }
    rows: list[dict[str, Any]] = []

    fit: BlockFit = fit_block_model(votes, task.seed, task.groups, task.blocks)
    model = block_model(fit.n_groups, fit.n_blocks)
    trained = model.estimate(train, seed=task.seed).value
    loglik = float(np.mean(np.asarray(trained.log_probability(votes))[held_out]))
    stability = subsample_stability(
        votes,
        lambda sub: np.asarray(model.estimate(sub, seed=task.seed).value.groups.labels),
        pairs=task.stability_pairs,
        seed=task.seed,
    )
    rows.append(
        common
        | {"method": BLOCK_MODEL, "config": f"icl/Q={fit.n_groups}/L={fit.n_blocks}"}
        | _scores(collective, fit.labels)
        | {"stability": stability, "heldout_loglik": loglik, "gain": loglik - baseline}
    )

    cache: dict[str, Any] = {}
    train_cache: dict[str, Any] = {}
    for config in hdbscan_grid():
        labels = fit_hdbscan(votes, config, cache)
        train_labels = fit_hdbscan(train, config, train_cache)
        loglik = float(np.mean(partition_log_probability(train, train_labels, held_out)))
        stability = math.nan
        if config == PRIMARY:
            stability = subsample_stability(
                votes,
                lambda sub, c=config: fit_hdbscan(sub, c),
                pairs=task.stability_pairs,
                seed=task.seed,
            )
        rows.append(
            common
            | {"method": "hdbscan", "config": config.key}
            | _scores(collective, labels)
            | {"stability": stability, "heldout_loglik": loglik, "gain": loglik - baseline}
        )
    return rows


def protocol_tasks(seeds: Iterable[int] = range(10)) -> list[Task]:
    """The grid of ``PROTOCOL.md``: every generator at 300 x 40, and the size sweep."""
    seeds = list(seeds)
    tasks = [Task(name, 300, 40, seed) for name in GENERATORS for seed in seeds]
    for size in (100, 1000):
        tasks += [Task(name, size, 40, seed) for name in ("planted", "null") for seed in seeds]
    return tasks


def confirmation_tasks() -> list[Task]:
    """Fresh seeds 10 to 19 at 300 x 40, to confirm a finding of the grid (``PROTOCOL.md``)."""
    return [Task(name, 300, 40, seed) for name in GENERATORS for seed in range(10, 20)]


def quick_tasks() -> list[Task]:
    """A small grid that runs in seconds."""
    return [
        Task(name, 60, 16, 0, stability_pairs=1, groups=(1, 2, 3), blocks=(1, 2))
        for name in GENERATORS
    ]


def _mean(values: list[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return float(np.mean(finite)) if finite else math.nan


def _fmt(value: float, digits: int = 2) -> str:
    return "n/a" if math.isnan(value) else f"{value:.{digits}f}"


def _clusters(values: list[int]) -> str:
    return f"{int(np.median(values))} [{min(values)}-{max(values)}]"


def summarise(rows: list[dict[str, Any]]) -> str:
    """The tables of ``summary.md``: one row per collective size, generator and method."""
    by: dict[tuple[int, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by[(row["n_voters"], row["generator"], row["method"], row["config"])].append(row)
    lines = [
        "| Voters | Generator | Method | ARI (noise = 1 cluster) | ARI (noise = singletons) "
        "| ARI clustered only (coverage) | Clusters, median [range] | False structure "
        "| Stability | Log-lik gain |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    keys = sorted({(k[0], k[1]) for k in by}, key=lambda k: (k[0], list(GENERATORS).index(k[1])))
    for n_voters, generator in keys:
        block = [
            r
            for (n, g, m, _), rs in by.items()
            if (n, g, m) == (n_voters, generator, BLOCK_MODEL)
            for r in rs
        ]
        primary = by[(n_voters, generator, "hdbscan", PRIMARY.key)]
        configs = {k[3]: v for k, v in by.items() if k[:3] == (n_voters, generator, "hdbscan")}
        with_truth = block[0]["true_groups"] > 0
        if with_truth:
            oracle_key = max(
                configs, key=lambda c: _mean([r["ari_noise_as_cluster"] for r in configs[c]])
            )
        else:
            oracle_key = min(
                configs, key=lambda c: _mean([float(r["n_clusters"] >= 2) for r in configs[c]])
            )
        for label, group in (
            ("Block model (ICL)", block),
            (f"HDBSCAN primary `{PRIMARY.key}`", primary),
            (f"HDBSCAN oracle `{oracle_key}`", configs[oracle_key]),
        ):
            clusters = [int(r["n_clusters"]) for r in group]
            false = _mean([float(c >= 2) for c in clusters]) if not with_truth else math.nan
            coverage = _mean([r["coverage"] for r in group])
            lines.append(
                f"| {n_voters} | {generator} | {label} "
                f"| {_fmt(_mean([r['ari_noise_as_cluster'] for r in group]))} "
                f"| {_fmt(_mean([r['ari_noise_as_singletons'] for r in group]))} "
                f"| {_fmt(_mean([r['ari_clustered_only'] for r in group]))} ({_fmt(coverage)}) "
                f"| {_clusters(clusters)} | {_fmt(false)} "
                f"| {_fmt(_mean([r['stability'] for r in group]))} "
                f"| {_fmt(_mean([r['gain'] for r in group]), 3)} |"
            )
    return "\n".join(lines) + "\n"


def sensitivity(rows: list[dict[str, Any]], n_voters: int = 300) -> str:
    """Every configuration at ``n_voters``: mean ARI (noise = 1 cluster) per generator with a
    truth, and the share of seeds with 2 clusters or more per generator without one."""
    rows = [r for r in rows if r["n_voters"] == n_voters]
    with_truth = [
        g for g in GENERATORS if any(r["generator"] == g and r["true_groups"] > 0 for r in rows)
    ]
    without = [
        g for g in GENERATORS if g not in with_truth and any(r["generator"] == g for r in rows)
    ]
    configs = [BLOCK_MODEL, *sorted({r["config"] for r in rows if r["method"] == "hdbscan"})]

    def of(generator: str, config: str) -> list[dict[str, Any]]:
        return [
            r
            for r in rows
            if r["generator"] == generator
            and (r["method"] == BLOCK_MODEL if config == BLOCK_MODEL else r["config"] == config)
        ]

    header = [
        "Configuration",
        *(f"ARI {g}" for g in with_truth),
        *(f"Structure in {g}" for g in without),
    ]
    lines = ["| " + " | ".join(header) + " |", "| --- |" + " ---: |" * (len(header) - 1)]
    for config in configs:
        cells = [
            _fmt(_mean([r["ari_noise_as_cluster"] for r in of(g, config)])) for g in with_truth
        ]
        cells += [
            _fmt(_mean([float(r["n_clusters"] >= 2) for r in of(g, config)])) for g in without
        ]
        name = "Block model (ICL)" if config == BLOCK_MODEL else f"HDBSCAN `{config}`"
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


_TEXT_COLUMNS = {"generator", "fingerprint", "method", "config"}
_INT_COLUMNS = {"seed", "n_voters", "n_items", "true_groups", "n_clusters"}


def _parse(column: str, value: str) -> Any:
    if column in _TEXT_COLUMNS:
        return value
    return int(value) if column in _INT_COLUMNS else float(value)


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Read ``runs.csv`` back, numbers as numbers."""
    with path.open(encoding="utf-8") as handle:
        return [{k: _parse(k, v) for k, v in row.items()} for row in csv.DictReader(handle)]


def main(argv: list[str] | None = None) -> None:
    """Run the grid and write ``runs.csv``, ``summary.md`` and ``versions.json`` in ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--summarise", type=Path, metavar="DIR")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--quick", action="store_true")
    grid.add_argument("--confirm", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.summarise is not None:
        rows = load_rows(args.summarise / "runs.csv")
        (args.summarise / "summary.md").write_text(summarise(rows), encoding="utf-8")
        (args.summarise / "sensitivity.md").write_text(sensitivity(rows), encoding="utf-8")
        return
    if args.out is None:
        parser.error("--out is required")
    tasks = (
        quick_tasks() if args.quick else confirmation_tasks() if args.confirm else protocol_tasks()
    )
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(run_task, tasks))
    else:
        results = [run_task(task) for task in tasks]
    rows = [row for result in results for row in result]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in row.items()})
    (args.out / "summary.md").write_text(summarise(rows), encoding="utf-8")
    sizes = {r["n_voters"] for r in rows}
    if 300 in sizes:
        (args.out / "sensitivity.md").write_text(sensitivity(rows), encoding="utf-8")
    versions = {
        "selene_compare": __version__,
        "civiqhub_selene": civiqhub_selene.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "grid": "quick" if args.quick else "confirmation" if args.confirm else "protocol",
        "primary_hdbscan": PRIMARY.key,
        "hdbscan_grid": [c.key for c in hdbscan_grid()],
    }
    (args.out / "versions.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
