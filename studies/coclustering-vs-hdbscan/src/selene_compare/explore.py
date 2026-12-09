# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Run the exploratory experiments behind the notebooks and write their tables.

    OMP_NUM_THREADS=1 python -m selene_compare.explore --out results/exploration --workers 4
    python -m selene_compare.explore --quick --out /tmp/q    # a small grid, to check the pipeline

Unlike ``run.py``, nothing here was fixed in a protocol before the run: these experiments
explore, on synthetic collectives, what the blocks of the co-clustering and the clusters
of HDBSCAN say of the items, of the voters and of bridging. Their tables are read by the
notebooks of ``notebooks/``. They hold scores per collective, never a label per voter.

Tables: ``items.csv`` (one row per collective, space and cluster size), ``items_mixed.csv``
(the mixed-membership model on the items), ``voters.csv`` (one row per collective),
``bridging.csv`` (one row per collective, observation rate and score) and ``clones.csv``
(one row per collective, score and planted block).
"""

import argparse
import csv
import json
import math
import platform
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from numpy.typing import NDArray
from sklearn.metrics import adjusted_rand_score, roc_auc_score

import civiqhub_selene
from civiqhub_selene.blocks import VoteMatrix
from selene_compare import __version__
from selene_compare import bridging as bridge
from selene_compare.designs import (
    DESIGNS,
    draw_design,
    draw_gradient,
    draw_ideal_points,
    thin_by_voter,
)
from selene_compare.generators import draw
from selene_compare.items import (
    ITEM_SPACES,
    cluster_items,
    fit_mixed,
    group_histogram_points,
    item_points,
)
from selene_compare.methods import block_model, fit_block_model
from selene_compare.metrics import relabel_noise
from selene_compare.stability import subsample
from selene_compare.voters import VOTER_LENSES, camps_seen, voter_lens

__all__ = [
    "BRIDGING_CASES",
    "ITEM_CASES",
    "RATES",
    "VOTER_CASES",
    "bridging_scores",
    "load_table",
    "main",
    "mask_votes",
    "mean_by",
    "run_bridging",
    "run_clones",
    "run_items",
    "run_voters",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Row = dict[str, Any]

ITEM_CASES: dict[str, tuple[str, dict[str, Any]]] = {
    "regimes": ("regimes", {}),
    "mirror": ("mirror", {}),
    "two_tone": ("two_tone", {}),
    "polarised": ("polarised", {}),
    "regimes_mixed_items": ("regimes", {"mixed_items": 0.2}),
    "polarised_mixed_items": ("polarised", {"mixed_items": 0.2}),
    "gradient": ("gradient", {}),
    "null": ("null", {}),
}
"""The collectives of the items experiment: a design and its options."""

VOTER_CASES = (
    "mirror",
    "mirror_mixed_voters",
    "mirror_mixed_thin",
    "polarised",
    "ideal_camps",
    "ideal_cloud",
    "blobs_2d",
    "continuum",
    "null",
)
"""The collectives of the voters experiment."""

BRIDGING_CASES = ("polarised", "ideal_camps", "ideal_cloud")
"""The collectives of the bridging experiment, each drawn with every cell voted."""

RATES = (0.7, 0.5, 0.3, 0.2, 0.15, 0.1)
"""The shares of cells kept in the bridging experiment."""

ITEM_SIZES = (3, 5, 8)
POLARISED_SHARES = (0.45, 0.35, 0.2)
ITEM_GRID = ((1, 2, 3, 4), (1, 2, 3, 4, 5, 6, 7))
VOTER_GRID = ((1, 2, 3, 4, 5), (1, 2, 3, 5))
BRIDGING_GRID = ((1, 2, 3, 4), (1, 2, 4, 6))
HALF_GRID = ((1, 2, 3, 4), (1, 3, 5))


def _ari(first: IntArray, second: IntArray) -> float:
    return float(adjusted_rand_score(first, second))


def _auc(flag: NDArray[np.bool_], score: FloatArray) -> float:
    if flag.all() or not flag.any():
        return math.nan
    return float(roc_auc_score(flag, score))


def _outlier(labels: IntArray, strength: FloatArray) -> FloatArray:
    return np.asarray(np.where(labels < 0, 1.0, 1.0 - strength), dtype=np.float64)


def _draw_item_case(case: str, n_voters: int, n_items: int, seed: int) -> Any:
    design, options = ITEM_CASES[case]
    if design == "gradient":
        return draw_gradient(n_voters, n_items, seed)
    return draw_design(design, n_voters, n_items, seed, **options)


def run_items(case: str, seed: int, n_voters: int = 300, n_items: int = 60) -> dict[str, list[Row]]:
    """The blocks of the block model against HDBSCAN on the items of one collective.

    The agreement with the planted blocks is scored on the items that belong to a single
    block: an item planted half in two blocks has no block to be compared with.
    """
    collective = _draw_item_case(case, n_voters, n_items, seed)
    votes = collective.votes
    truth = collective.item_truth
    has_truth = truth is not None and len(np.unique(truth)) > 1
    mixed_items = (
        collective.item_memberships.max(axis=1) < 0.99
        if collective.item_memberships is not None
        else np.zeros(n_items, dtype=bool)
    )
    pure = ~mixed_items
    fit = fit_block_model(votes, seed, *ITEM_GRID)
    blocks = np.asarray(fit.value.blocks.labels, dtype=np.int64)
    base: Row = {
        "case": case,
        "seed": seed,
        "true_blocks": len(collective.block_names) if truth is not None else 0,
        "lbm_groups": fit.n_groups,
        "lbm_blocks": fit.n_blocks,
        "lbm_ari_truth": _ari(truth[pure], blocks[pure]) if has_truth else math.nan,
    }
    rows: list[Row] = []
    forced: dict[int, IntArray] = {fit.n_blocks: blocks}
    for space in (*ITEM_SPACES, "group_histogram"):
        if space == "group_histogram":
            points = group_histogram_points(votes, np.asarray(fit.value.group_memberships))
        else:
            points = item_points(votes, space)
        for size in ITEM_SIZES:
            found = cluster_items(points, size)
            labels = relabel_noise(found.labels, "noise_as_singletons")
            count = found.n_clusters
            if count not in forced and 1 <= count <= ITEM_GRID[1][-1]:
                value = block_model(fit.n_groups, count).estimate(votes, seed=seed).value
                forced[count] = np.asarray(value.blocks.labels, dtype=np.int64)
            rows.append(
                {
                    **base,
                    "space": space,
                    "min_cluster_size": size,
                    "clusters": count,
                    "noise_share": found.noise_share,
                    "same_count": int(count == fit.n_blocks),
                    "ari_lbm": _ari(blocks, labels),
                    "ari_lbm_same_count": _ari(forced[count], labels)
                    if count in forced
                    else math.nan,
                    "ari_truth": _ari(truth[pure], labels[pure]) if has_truth else math.nan,
                    "noise_mixed": float(np.mean(found.labels[mixed_items] < 0))
                    if mixed_items.any()
                    else math.nan,
                    "noise_pure": float(np.mean(found.labels[~mixed_items] < 0)),
                    "auc_mixed": _auc(mixed_items, _outlier(found.labels, found.strength)),
                }
            )
    mixed_rows: list[Row] = []
    if truth is not None and collective.voter_memberships.shape[1] > 1:
        n_groups = collective.voter_memberships.shape[1]
        n_blocks = len(collective.block_names)
        value = fit_mixed(votes, n_groups, n_blocks, seed)
        phi = np.asarray(value.block_memberships, dtype=np.float64)
        mixedness = 1.0 - phi.max(axis=1)
        mixed_rows.append(
            {
                **base,
                "mm_groups": n_groups,
                "mm_blocks": n_blocks,
                "mm_ari_truth": _ari(truth[pure], phi.argmax(axis=1)[pure]),
                "mm_ari_lbm": _ari(blocks, phi.argmax(axis=1)),
                "mixedness_pure": float(mixedness[~mixed_items].mean()),
                "mixedness_mixed": float(mixedness[mixed_items].mean())
                if mixed_items.any()
                else math.nan,
                "auc_mixed": _auc(mixed_items, mixedness),
            }
        )
    return {"items": rows, "items_mixed": mixed_rows}


def _draw_voter_case(
    case: str, n_voters: int, n_items: int, seed: int
) -> tuple[VoteMatrix, IntArray | None, NDArray[np.bool_] | None, FloatArray | None]:
    """Votes, planted groups, planted mixed voters and the share of cells each voter kept."""
    if case in {"blobs_2d", "continuum", "null"}:
        collective = draw(case, n_voters, n_items, seed)
        return collective.votes, collective.truth, None, None
    if case.startswith("ideal"):
        camps = case == "ideal_camps"
        votes, positions, _, _ = draw_ideal_points(
            n_voters, n_items, seed, camps=camps, vote_rate=0.7
        )
        truth = (positions > 0).astype(np.int64) if camps else None
        return votes, truth, None, None
    name = "polarised" if case == "polarised" else "mirror"
    design = draw_design(
        name, n_voters, n_items, seed, mixed_voters=0.3 if "mixed" in case else 0.0
    )
    mixed = design.voter_memberships.max(axis=1) < 0.99
    if case.endswith("thin"):
        thinned, kept = thin_by_voter(design.votes, seed)
        return thinned, design.voter_truth, mixed, kept
    return design.votes, design.voter_truth, mixed if mixed.any() else None, None


def _memberships(labels: IntArray) -> FloatArray:
    """Indicator memberships of the labels; a negative label gives a row of zeros."""
    n_groups = max(int(labels.max(initial=-1)) + 1, 1)
    table = np.zeros((labels.shape[0], n_groups))
    kept = labels >= 0
    table[np.flatnonzero(kept), labels[kept]] = 1.0
    return table


def bridging_scores(
    votes: VoteMatrix, seed: int, grid: tuple[tuple[int, ...], tuple[int, ...]] = BRIDGING_GRID
) -> dict[str, FloatArray]:
    """Every bridging score of the study on one vote matrix, by name.

    ``approval`` is the plain approval rate. ``PD``, ``HPD`` and ``p-mean`` are the mean
    split functions of the paper. ``GAC polis`` is the group-aware consensus on the groups
    of the Polis pipeline. The scores named ``lbm`` read the groups of the latent block
    model whose shape the ICL chose on these votes.
    """
    approve, voted = bridge.approvals(votes)
    scores: dict[str, FloatArray] = {
        "approval": np.nan_to_num(approve.sum(axis=0) / np.maximum(voted.sum(axis=0), 1)),
        "PD": bridge.pairwise_disagreement(approve, voted),
        "HPD": bridge.harmonic_pairwise_disagreement(approve, voted),
        "p-mean": bridge.p_mean(approve, voted),
    }
    polis = _memberships(bridge.polis_groups(approve, voted, seed))
    scores["GAC polis"] = bridge.group_aware_consensus(bridge.group_approval(approve, voted, polis))
    fit = fit_block_model(votes, seed, *grid)
    groups = np.asarray(fit.value.group_memberships, dtype=np.float64)
    blocks = np.asarray(fit.value.block_memberships, dtype=np.float64)
    shares = groups.sum(axis=0) / groups.sum()
    rates = bridge.group_approval(approve, voted, groups)
    shrunk = bridge.shrunk_group_approval(approve, voted, groups, blocks)
    scores["GAC lbm"] = bridge.group_aware_consensus(rates)
    scores["min lbm"] = bridge.smallest_group_approval(rates)
    scores["PD lbm"] = bridge.group_pairwise_disagreement(rates, shares)
    scores["PD lbm shrunk"] = bridge.group_pairwise_disagreement(shrunk, shares)
    return scores


def run_voters(
    case: str, seed: int, n_voters: int = 300, n_items: int = 60
) -> dict[str, list[Row]]:
    """Groups, camps, mixed voters and the stability of bridging ranks on one collective."""
    votes, truth, mixed, kept = _draw_voter_case(case, n_voters, n_items, seed)
    fit = fit_block_model(votes, seed, *VOTER_GRID)
    seen = camps_seen(votes)
    row: Row = {
        "case": case,
        "seed": seed,
        "true_groups": 1 if truth is None else len(np.unique(truth)),
        "lbm_groups": fit.n_groups,
        "lbm_blocks": fit.n_blocks,
        **{f"clusters_{lens}": seen[lens] for lens in VOTER_LENSES},
        "clusters_any_lens": max(seen.values()),
    }
    if mixed is not None:
        value = fit_mixed(votes, 3, len(DESIGNS["mirror"]), seed)
        mixedness = np.asarray(value.mixedness, dtype=np.float64)
        found = cluster_items(voter_lens(votes, "spectral3_unit"), 15)
        outlier = _outlier(found.labels, found.strength)
        row.update(
            {
                "mm_ari_truth": _ari(truth, np.asarray(value.group_index)),
                "mixedness_pure": float(mixedness[~mixed].mean()),
                "mixedness_mixed": float(mixedness[mixed].mean()),
                "auc_mixed_mm": _auc(mixed, mixedness),
                "auc_mixed_hdbscan": _auc(mixed, outlier),
                "noise_mixed": float(np.mean(found.labels[mixed] < 0)),
                "noise_pure": float(np.mean(found.labels[~mixed] < 0)),
            }
        )
        if kept is not None:
            row["corr_mixedness_kept"] = float(np.corrcoef(mixedness, kept)[0, 1])
            row["corr_outlier_kept"] = float(np.corrcoef(outlier, kept)[0, 1])
    order = np.random.default_rng(70_000 + seed).permutation(n_voters)
    halves = [
        bridging_scores(subsample(votes, np.sort(part)), seed, HALF_GRID)
        for part in (order[: n_voters // 2], order[n_voters // 2 :])
    ]
    for name in halves[0]:
        row[f"half_tau_{name}"] = bridge.kendall_tau(halves[0][name], halves[1][name])
    return {"voters": [row]}


def mask_votes(votes: VoteMatrix, rate: float, seed: int) -> VoteMatrix:
    """Keep each cell with probability ``rate``; a cell left out is not shown."""
    rng = np.random.default_rng(80_000 + seed)
    levels = np.asarray(votes.levels, dtype=np.int64)
    kept = np.asarray(votes.shown, dtype=bool) & (rng.random(levels.shape) < rate)
    return VoteMatrix.from_arrays(np.where(kept, levels, 0), shown=kept)


def run_bridging(
    case: str,
    seed: int,
    n_voters: int = 300,
    n_items: int = 60,
    rates: tuple[float, ...] = RATES,
) -> dict[str, list[Row]]:
    """How the rank of the items under each bridging score holds when votes are missing.

    Each score is compared with its own rank on the complete votes, as in the paper, and
    with a common reference: the pairwise disagreement of the population for the design,
    whose approval probabilities are known, and of the complete votes otherwise.
    """
    intercepts: FloatArray | None = None
    if case == "polarised":
        design = draw_design(
            "polarised", n_voters, n_items, seed, group_shares=POLARISED_SHARES, vote_rate=1.0
        )
        votes = design.votes
        shares = design.voter_memberships.mean(axis=0)
        reference = bridge.group_pairwise_disagreement(design.approval, shares)
    else:
        votes, _, _, intercepts = draw_ideal_points(
            n_voters, n_items, seed, camps=case == "ideal_camps", camp_share=0.65
        )
        reference = None
    complete = bridging_scores(votes, seed)
    if reference is None:
        reference = complete["PD"]
    rows: list[Row] = []
    for name, scores in complete.items():
        rows.append(
            {
                "case": case,
                "seed": seed,
                "rate": 1.0,
                "score": name,
                "tau_own": 1.0,
                "tau_reference": bridge.kendall_tau(scores, reference),
                "tau_approval": bridge.kendall_tau(scores, complete["approval"]),
                "tau_intercept": bridge.kendall_tau(scores, intercepts)
                if intercepts is not None
                else math.nan,
            }
        )
    for rate in rates:
        partial = bridging_scores(mask_votes(votes, rate, seed), seed)
        for name, scores in partial.items():
            rows.append(
                {
                    "case": case,
                    "seed": seed,
                    "rate": rate,
                    "score": name,
                    "tau_own": bridge.kendall_tau(scores, complete[name]),
                    "tau_reference": bridge.kendall_tau(scores, reference),
                    "tau_approval": math.nan,
                    "tau_intercept": math.nan,
                }
            )
    return {"bridging": rows}


def run_clones(seed: int, n_voters: int = 300, n_items: int = 60) -> dict[str, list[Row]]:
    """What happens to pairwise disagreement when one divide has four times more items.

    The design ``polarised`` is drawn with blocks of equal sizes, then with four times
    more items in its first block. The splits are weighted uniformly, as in the paper, by
    the planted blocks, and by the blocks the block model finds.
    """
    rows: list[Row] = []
    for variant, block_shares in (("even", (1, 1, 1, 1, 1)), ("skewed", (4, 1, 1, 1, 1))):
        design = draw_design(
            "polarised",
            n_voters,
            n_items,
            seed,
            group_shares=POLARISED_SHARES,
            block_shares=block_shares,
        )
        truth = design.item_truth
        assert truth is not None
        approve, voted = bridge.approvals(design.votes)
        fit = fit_block_model(design.votes, seed, *ITEM_GRID)
        found = np.asarray(fit.value.blocks.labels, dtype=np.int64)
        scores = {
            "PD": bridge.pairwise_disagreement(approve, voted),
            "PD by planted block": bridge.pairwise_disagreement(
                approve, voted, bridge.block_split_weights(truth)
            ),
            "PD by found block": bridge.pairwise_disagreement(
                approve, voted, bridge.block_split_weights(found)
            ),
        }
        for name, values in scores.items():
            for block, regime in enumerate(design.block_names):
                rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "score": name,
                        "block": regime,
                        "items": int(np.sum(truth == block)),
                        "mean_score": float(values[truth == block].mean()),
                        "lbm_blocks": fit.n_blocks,
                    }
                )
    return {"clones": rows}


_RUNNERS: dict[str, Callable[..., dict[str, list[Row]]]] = {
    "items": run_items,
    "voters": run_voters,
    "bridging": run_bridging,
}


def _run(task: tuple[Any, ...]) -> dict[str, list[Row]]:
    kind, *arguments = task
    if kind == "clones":
        return run_clones(*arguments)
    return _RUNNERS[kind](*arguments)


def _tasks(quick: bool) -> list[tuple[Any, ...]]:
    if quick:
        size = (60, 20)
        return [
            ("items", "regimes", 0, *size),
            ("items", "gradient", 0, *size),
            ("voters", "mirror_mixed_thin", 0, *size),
            ("voters", "continuum", 0, *size),
            ("bridging", "polarised", 0, *size, (0.5,)),
            ("bridging", "ideal_cloud", 0, *size, (0.5,)),
            ("clones", 0, *size),
        ]
    seeds = range(10)
    tasks: list[tuple[Any, ...]] = [("items", case, seed) for case in ITEM_CASES for seed in seeds]
    tasks += [("voters", case, seed) for case in VOTER_CASES for seed in seeds]
    tasks += [("bridging", case, seed) for case in BRIDGING_CASES for seed in seeds]
    tasks += [("clones", seed) for seed in seeds]
    return tasks


def _write(path: Path, rows: list[Row]) -> None:
    columns: list[str] = []
    for row in rows:
        columns.extend(column for column in row if column not in columns)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: repr(v) if isinstance(v, float) else v for k, v in row.items()})


def load_table(path: Path | str) -> list[Row]:
    """Read a table written by this module: numbers as numbers, the rest as text."""
    rows: list[Row] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: Row = {}
            for column, value in raw.items():
                try:
                    number = float(value)
                except ValueError:
                    row[column] = value if value != "" else math.nan
                    continue
                row[column] = int(number) if number.is_integer() and "." not in value else number
            rows.append(row)
    return rows


def mean_by(rows: Iterable[Row], keys: tuple[str, ...], value: str) -> dict[tuple[Any, ...], float]:
    """The mean of the column ``value`` for each combination of ``keys``, NaN left out."""
    groups: dict[tuple[Any, ...], list[float]] = {}
    for row in rows:
        number = row.get(value, math.nan)
        if isinstance(number, (int, float)) and not math.isnan(number):
            groups.setdefault(tuple(row[key] for key in keys), []).append(float(number))
    return {key: float(np.mean(numbers)) for key, numbers in groups.items()}


def main(argv: list[str] | None = None) -> None:
    """Run the experiments and write their tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    tasks = _tasks(args.quick)
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(_run, tasks))
    else:
        results = [_run(task) for task in tasks]
    tables: dict[str, list[Row]] = {}
    for result in results:
        for name, rows in result.items():
            tables.setdefault(name, []).extend(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if rows:
            _write(args.out / f"{name}.csv", rows)
    versions = {
        "selene_compare": __version__,
        "civiqhub_selene": civiqhub_selene.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "quick": bool(args.quick),
        "tasks": len(tasks),
    }
    (args.out / "versions.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
