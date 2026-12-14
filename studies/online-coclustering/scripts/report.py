# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501, RUF001

"""Read the raw records of the experiments and compute the verdicts of PROTOCOL.md.

    python scripts/report.py --raw /path/to/raw --out results/experiments

Writes ``summary.json`` (every number behind a verdict) and ``REPORT.md`` (the verdicts and
their tables). Each verdict is ``confirmed``, ``refuted`` or ``inconclusive``, by the
thresholds of PREDICTIONS.md, read as PROTOCOL.md says.
"""

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from selene_stream.experiments import kappa_bounds

Record = dict[Any, Any]


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def _jobs(raw: Path, experiment: str) -> list[Path]:
    folder = raw / experiment
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if (p / "job.json").exists())


def _mean_se(values: list[float]) -> tuple[float, float, int]:
    array = np.array([v for v in values if np.isfinite(v)], dtype=np.float64)
    if array.size == 0:
        return float("nan"), float("nan"), 0
    se = float(array.std(ddof=1) / math.sqrt(array.size)) if array.size > 1 else float("nan")
    return float(array.mean()), se, int(array.size)


def _fmt(value: float, digits: int = 4) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}g}"


def _decay(values: np.ndarray) -> float:
    positive = values > 0
    if positive.sum() < 3:
        return float("nan")
    index = np.flatnonzero(positive).astype(np.float64)
    return float(np.exp(np.polyfit(index, np.log(values[positive]), 1)[0]))


# E2 ----------------------------------------------------------------------------------------


def report_e2(raw: Path) -> Record:
    rows = [_load(job / "e2.json") for job in _jobs(raw, "E2")]
    out: Record = {"jobs": len(rows)}
    if not rows:
        return out
    # P1 on the fixed table.
    energy = [e for row in rows for e in row["energy"]]
    steps = sum(e["steps"] for e in energy)
    decreases = sum(e["decreases"] for e in energy)
    worst = min((e["min_relative_change"] for e in energy), default=float("nan"))
    out["P1_fixed"] = {"runs": len(energy), "steps": steps, "decreases": decreases, "worst": worst}
    # P2a.
    p2a: Record = {}
    for row in rows:
        if row["cells"] != 10:
            continue
        for config in row["configs"]:
            key = f"R{config['pass_every']}-{config['activity']}-{config['estep']}"
            entry = p2a.setdefault(key, defaultdict(list))
            entry["stable"].append(bool(row["stable"]))
            for name in ("r", "r_low", "kappa", "kappa_period", "kappa_low", "kappa_high"):
                entry[name].append(config.get(name, float("nan")))
            entry["rho"].append(row["rho"])
            entry["f_bar"].append(config["f_bar"])
            entry["reached"].append(bool(config.get("reached", True)))
    table: Record = {}
    verdicts = []
    for key, entry in sorted(p2a.items()):
        stable = np.array(entry["stable"])
        chosen = [v for v, s in zip(entry["r"], stable, strict=True) if s]
        lows = [v for v, s in zip(entry["r_low"], stable, strict=True) if s]
        r, r_se, n = _mean_se(chosen)
        r_low, _, _ = _mean_se(lows)
        line = {
            "r": r,
            "r_se": r_se,
            "r_low": r_low,
            "seeds_stable": n,
            "seeds": len(entry["r"]),
            "rho": _mean_se(entry["rho"])[0],
            "kappa": _mean_se(entry["kappa"])[0],
            "kappa_period": _mean_se(entry["kappa_period"])[0],
            "kappa_low": _mean_se(entry["kappa_low"])[0],
            "kappa_high": _mean_se(entry["kappa_high"])[0],
            "f_bar": _mean_se(entry["f_bar"])[0],
            "all_reached": all(entry["reached"]),
            "share_inside": float(
                np.mean([0.5 <= a <= 2 * b for a, b in zip(chosen, lows, strict=True)])
            )
            if chosen
            else float("nan"),
        }
        table[key] = line
        if key.endswith("exact") and n > 0:
            if r < 1 / 3 or r > 3 * r_low:
                verdicts.append("refuted")
            elif 0.5 <= r <= 2 * r_low:
                verdicts.append("confirmed")
            else:
                verdicts.append("inconclusive")
    out["P2a"] = table
    out["P2a_verdict"] = (
        "refuted"
        if "refuted" in verdicts
        else "confirmed"
        if verdicts and all(v == "confirmed" for v in verdicts)
        else "inconclusive"
    )
    # P6.
    levels: Record = {}
    for row in rows:
        config = next(
            c
            for c in row["configs"]
            if c["pass_every"] == 5 and c["activity"] == "uniform" and c["estep"] == "exact"
        )
        entry = levels.setdefault(row["cells"], defaultdict(list))
        entry["stable"].append(bool(row["stable"]))
        entry["one_minus_rho"].append(1 - row["rho"] if row["stable"] else float("nan"))
        entry["one_minus_kappa"].append(1 - config["kappa"] if row["stable"] else float("nan"))
        entry["one_minus_rho_engine"].append(1 - row["rho_engine"])
        entry["seed"].append(row["seed"])
    p6: Record = {}
    for cells in sorted(levels):
        entry = levels[cells]
        p6[str(cells)] = {
            "one_minus_rho": _mean_se(entry["one_minus_rho"]),
            "one_minus_kappa": _mean_se(entry["one_minus_kappa"]),
            "one_minus_rho_engine": _mean_se(entry["one_minus_rho_engine"]),
            "stable_share": float(np.mean(entry["stable"])),
        }
    out["P6"] = p6
    ordered = sorted(levels)
    unstable = any(np.mean(levels[c]["stable"]) < 0.5 for c in ordered)
    means = [p6[str(c)]["one_minus_rho"][0] for c in ordered]
    kappas = [p6[str(c)]["one_minus_kappa"] for c in ordered]

    def paired(values: str, a: int, b: int) -> tuple[float, float]:
        first = dict(zip(levels[a]["seed"], levels[a][values], strict=True))
        second = dict(zip(levels[b]["seed"], levels[b][values], strict=True))
        diffs = [second[s] - first[s] for s in first if s in second]
        mean, se, _ = _mean_se(diffs)
        return mean, se

    steps_rho = [paired("one_minus_rho", a, b) for a, b in itertools.pairwise(ordered)]
    steps_kappa = [paired("one_minus_kappa", a, b) for a, b in itertools.pairwise(ordered)]
    out["P6_steps"] = {"rho": steps_rho, "kappa": steps_kappa}
    if unstable or len(ordered) < 4:
        verdict = "inconclusive"
    elif any(m < -2 * se for m, se in steps_rho) or (
        np.nanmax(means) / np.nanmin(means) - 1 <= 0.10
    ):
        verdict = "refuted"
    elif all(m > 0 for m, _ in steps_rho) and all(m >= -2 * se for m, se in steps_kappa):
        verdict = "confirmed"
    else:
        verdict = "inconclusive"
    out["P6_verdict"] = verdict
    out["P6_kappa_means"] = [k[0] for k in kappas]
    return out


# E3a ---------------------------------------------------------------------------------------


def _run(path: Path) -> Record:
    data: Record = _load(path)
    return data


def _p5_rule(p5: Record) -> str:
    """The rule of P5 on the mean ratios TV(warm) / TV(cold), by ``beta{b}-{variant}``."""
    nan = (float("nan"), float("nan"), 0)
    must = [
        "beta1.0-stored",
        "beta1.0-exact",
        "beta1.2-stored",
        "beta1.2-exact",
        "beta1.2-recomputed",
    ]
    if any(
        p5.get(k, nan)[0] > 1.5
        for k in ("beta1.0-stored", "beta1.0-exact", "beta1.2-stored", "beta1.2-exact")
    ):
        return "refuted"
    if all(p5.get(k, nan)[0] <= 1.1 for k in must):
        return "confirmed"
    return "inconclusive"


def _weighted_p5(raw: Path) -> Record:
    """Added after the freeze, read by no verdict: the ratios of P5 with the TV weighted by
    the mass of the co-clusters (``scripts/p5_weighted.py``), and the rule of P5 applied to
    them."""
    path = raw / "E3a" / "P5_weighted.json"
    if not path.exists():
        return {}
    records = _load(path)
    ratios: Record = defaultdict(lambda: defaultdict(list))
    reproduced = 0.0
    for record in records:
        names = [name for name in record if isinstance(record[name], dict)]
        for name in names:
            entry = record[name]
            reproduced = max(reproduced, abs(entry["plain"] - entry["plain_recorded"]))
            if name == "cold":
                continue
            key = f"beta{record['beta']}-{name}"
            for kind in ("plain", "weighted", "weighted_own"):
                ratios[key][kind].append(entry[kind] / record["cold"][kind])
    means = {
        key: {kind: _mean_se(values) for kind, values in kinds.items()}
        for key, kinds in ratios.items()
    }
    return {
        "ratios": means,
        "rule": {
            kind: _p5_rule({key: line[kind] for key, line in means.items()})
            for kind in ("plain", "weighted", "weighted_own")
        },
        "reproduced_within": reproduced,
        "jobs": len(records),
    }


def _edges(final: Record, floor: float = 1e-5, spread: float = 0.3) -> dict[str, int]:
    """The co-clusters of a final state on an edge of the domain of the response model: a
    vote rate at its floor or ceiling (``min_probability``), a spread at ``min_spread``."""
    rate = np.asarray(final["vote_rate"], dtype=np.float64)
    width = np.asarray(final["latent_spread"], dtype=np.float64)
    return {
        "vote_rate_floor": int((rate <= floor).sum()),
        "vote_rate_ceiling": int((rate >= 1.0 - floor).sum()),
        "spread_floor": int((width <= spread + 1e-9).sum()),
    }


def report_e3a(raw: Path) -> Record:
    out: Record = {}
    energy = {"batches": 0, "decreases": 0, "worst": float("inf"), "data_min": float("inf")}
    zeros: Record = defaultdict(lambda: defaultdict(list))
    persistence: Record = defaultdict(lambda: [0, 0])
    gaps: Record = defaultdict(lambda: defaultdict(dict))
    ratio: Record = defaultdict(list)
    polish_info: Record = defaultdict(list)
    tv_cold_vs_cells: list[tuple[float, float]] = []
    edges: Record = defaultdict(lambda: defaultdict(int))
    beta12_zero_warm = 0
    for job in _jobs(raw, "E3a"):
        spec = _load(job / "job.json")
        seed, beta = spec["seed"], spec["beta"]
        for variant in ("exact", "stored", "recomputed"):
            run = _run(job / f"{variant}.json")
            checkpoints = run["checkpoints"]
            if variant == "exact":
                for row in run["batches"]:
                    after, events = row["free_energy"], row["free_energy_after_events"]
                    change = (after - events) / abs(after)
                    energy["batches"] += 1
                    energy["decreases"] += int(change < -1e-9)
                    energy["worst"] = min(energy["worst"], change)
                    energy["data_min"] = min(
                        energy["data_min"],
                        row["free_energy_after_events"] - row["free_energy_before"],
                    )
            later = checkpoints[1:]
            key = f"beta{beta}-{variant}"
            for name in ("zeros_target", "zeros_spurious", "zeros_between", "zeros_warm"):
                zeros[key][name].append(sum(c.get(name, 0) for c in later))
            zeros[key]["seed"].append(seed)
            zeros[key]["checkpoints"].append(len(later))
            for before, after in itertools.pairwise(later):
                still = {tuple(p) for p in after.get("zeros_warm_pairs", [])}
                spurious = [tuple(p) for p in before.get("zeros_spurious_pairs", [])]
                persistence[key][0] += sum(p in still for p in spurious)
                persistence[key][1] += len(spurious)
            gaps[key][seed] = float(
                np.mean(
                    [c["objective_per_cell_cold"] - c["objective_per_cell_warm"] for c in later]
                )
            )
            last = checkpoints[-1]
            ratio[key].append(last["tables_warm"] / last["tables_cold"])
            found = _edges(run["final"])
            edges[key]["runs"] += 1
            for name, count in found.items():
                edges[key][name] += count
                edges[key][f"runs_{name}"] += int(count > 0)
            if beta == 1.2:
                beta12_zero_warm += sum(c.get("zeros_warm", 0) for c in later)
            if variant == "exact":
                for c in later:
                    polish_info[f"beta{beta}"].append(
                        (
                            c["objective_per_cell_cold"] - c["objective_per_cell_coldraw"],
                            c.get("cold_polish_iterations", 0),
                            bool(c.get("cold_polish_converged", False)),
                            c["tables_coldraw"],
                            c["tables_cold"],
                        )
                    )
                    tv_cold_vs_cells.append((c["cells"], c["tables_cold"]))
    if not ratio:
        return out
    out["P1_stream"] = energy
    remeasured = raw / "E3a" / "P1_remeasured.json"
    if remeasured.exists():
        records = _load(remeasured)
        out["P1_stream_remeasured"] = {
            "streams": len(records),
            "batches": sum(r["batches"] for r in records),
            "decreases": sum(r["decreases"] for r in records),
            "worst": min(r["worst"] for r in records),
            "trajectory_gap": max(r.get("trajectory_gap", float("nan")) for r in records),
        }
    # P4.
    p4: Record = {}
    for key, entry in zeros.items():
        p4[key] = {
            name: _mean_se(
                [v / max(n, 1) for v, n in zip(entry[name], entry["checkpoints"], strict=True)]
            )
            for name in ("zeros_target", "zeros_spurious", "zeros_between", "zeros_warm")
        }
        p4[key]["persistence"] = (
            persistence[key][0] / persistence[key][1] if persistence[key][1] else float("nan")
        )
        p4[key]["persistence_counts"] = list(persistence[key])
    out["P4"] = p4
    exact = zeros["beta1.0-exact"]
    target, spurious = sum(exact["zeros_target"]), sum(exact["zeros_spurious"])
    share_target = target / (target + spurious) if target + spurious else float("nan")

    def paired_spurious(a: str, b: str) -> tuple[float, float]:
        first = dict(zip(zeros[a]["seed"], zeros[a]["zeros_spurious"], strict=True))
        second = dict(zip(zeros[b]["seed"], zeros[b]["zeros_spurious"], strict=True))
        mean, se, _ = _mean_se(
            [
                (second[s] - first[s]) / max(zeros[a]["checkpoints"][0], 1)
                for s in first
                if s in second
            ]
        )
        return mean, se

    diff, diff_se = paired_spurious("beta1.0-stored", "beta1.0-recomputed")
    persist = [p4[k]["persistence"] for k in ("beta1.0-stored", "beta1.0-recomputed")]
    persist_all = sum(persistence[k][0] for k in persistence if k.startswith("beta1.0"))
    persist_n = sum(persistence[k][1] for k in persistence if k.startswith("beta1.0"))
    persist_share = persist_all / persist_n if persist_n else float("nan")
    gap_stored = gaps["beta1.2-stored"]
    gap_recomputed = gaps["beta1.2-recomputed"]
    gap_diff, gap_diff_se, _ = _mean_se(
        [gap_recomputed[s] - gap_stored[s] for s in gap_stored if s in gap_recomputed]
    )
    gap_mean_stored = _mean_se(list(gap_stored.values()))[0]
    gap_mean_recomputed = _mean_se(list(gap_recomputed.values()))[0]
    out["P4_numbers"] = {
        "exact_share_target": share_target,
        "spurious_recomputed_minus_stored": (diff, diff_se),
        "persistence_beta1": persist_share,
        "persistence_by_variant": persist,
        "gap_beta12_stored": gap_mean_stored,
        "gap_beta12_recomputed": gap_mean_recomputed,
        "gap_beta12_difference": (gap_diff, gap_diff_se),
        "warm_zeros_beta12": beta12_zero_warm,
        "gaps_all": {k: _mean_se(list(v.values())) for k, v in gaps.items()},
    }
    verdicts = {}
    verdicts["a"] = (
        "confirmed" if share_target >= 0.8 else "refuted" if share_target < 0.5 else "inconclusive"
    )
    if (np.isfinite(diff) and diff <= 0) or (np.isfinite(persist_share) and persist_share < 0.5):
        verdicts["b"] = "refuted"
    elif diff > 2 * diff_se and persist_share >= 0.9:
        verdicts["b"] = "confirmed"
    else:
        verdicts["b"] = "inconclusive"
    if gap_mean_recomputed > 2 * gap_mean_stored and gap_mean_recomputed > 0:
        verdicts["c"] = "refuted"
    elif abs(gap_diff) <= 2 * gap_diff_se:
        verdicts["c"] = "confirmed"
    else:
        verdicts["c"] = "inconclusive"
    out["P4_verdicts"] = verdicts
    # P5.
    p5: Record = defaultdict(lambda: (float("nan"), float("nan"), 0))
    p5.update({key: _mean_se(values) for key, values in ratio.items()})
    out["P5"] = dict(p5)
    out["P5_verdict"] = _p5_rule(p5)
    out["P5_weighted"] = _weighted_p5(raw)
    out["edges"] = {key: dict(value) for key, value in edges.items()}
    cells = np.array([c for c, _ in tv_cold_vs_cells], dtype=np.float64)
    tv = np.array([t for _, t in tv_cold_vs_cells], dtype=np.float64)
    out["P5_slope_tv_cold"] = (
        float(np.polyfit(np.log(cells), np.log(tv), 1)[0]) if cells.size > 2 else float("nan")
    )
    out["cold_polish"] = {
        key: {
            "gap_per_cell": _mean_se([v[0] for v in values]),
            "iterations_mean": float(np.mean([v[1] for v in values])),
            "converged_share": float(np.mean([v[2] for v in values])),
            "tv_truth_raw": _mean_se([v[3] for v in values]),
            "tv_truth_polished": _mean_se([v[4] for v in values]),
        }
        for key, values in polish_info.items()
    }
    return out


# Setpoints ---------------------------------------------------------------------------------


def _setpoints(run: Record) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batches, e, delta, usable (no flag, no label change since the previous), times."""
    points = run["setpoints"]
    batches = np.array([p["batch"] for p in points], dtype=np.float64)
    times = np.array([p["time"] for p in points], dtype=np.float64)
    e = np.array([p["e"] for p in points], dtype=np.float64)
    s_pol = np.array([p["s_pol"] for p in points], dtype=np.float64)
    delta = np.full(len(points), np.nan)
    delta[1:] = np.abs(np.diff(s_pol, axis=0)).sum(axis=1)
    labels = [(tuple(p["label_groups"]), tuple(p["label_blocks"])) for p in points]
    changed = np.zeros(len(points), dtype=bool)
    changed[1:] = [a != b for a, b in itertools.pairwise(labels)]
    flagged = np.array([p["flagged"] for p in points], dtype=bool)
    usable = ~flagged & ~changed
    return batches, e, delta, usable, times


def _controls(runs: list[Record]) -> Record:
    gaps = [p["full_gap"] for run in runs for p in run["setpoints"] if "full_gap" in p]
    converged = [p["full_converged"] for run in runs for p in run["setpoints"] if "full_gap" in p]
    return {
        "count": len(gaps),
        "max_gap": float(max(gaps)) if gaps else float("nan"),
        "all_converged": bool(all(converged)) if converged else False,
        "ok": bool(gaps) and max(gaps) <= 0.2,
    }


def _gain(point: Record) -> float:
    """What polishing gains on J, per shown cell: small means the warm state sits on a flat
    stretch of J, slow but harmless."""
    return float(point["objective_per_cell_pol"] - point["objective_per_cell_start"])


def _descriptive(runs: list[Record], pass_every: int | None) -> Record:
    """Measures read next to e but by no verdict (asked after the freeze; PROTOCOL.md).

    On the usable setpoints of the second half of each run: the J gain of polishing, the
    rate rho of each stable setpoint, and with ``pass_every`` the bound kappa_low that each
    of these rates gives with the share of cells visited in that half.
    """
    gains, rhos, lows, stable, total = [], [], [], 0, 0
    for run in runs:
        batches, _e, _delta, usable, _times = _setpoints(run)
        if not batches.size:
            continue
        half = (batches > batches.max() / 2) & usable
        points = [p for p, keep in zip(run["setpoints"], half, strict=True) if keep]
        if not points:
            continue
        gains.append(float(np.mean([_gain(p) for p in points])))
        later = [b for b in run["batches"] if b["batch"] > batches.max() / 2]
        share = float(np.mean([b["visited_share"] for b in later])) if later else float("nan")
        for p in points:
            total += 1
            if p["stable"] and np.isfinite(p["rho"]) and p["rho"] < 1:
                stable += 1
                rhos.append(float(p["rho"]))
                if pass_every:
                    lows.append(kappa_bounds(float(p["rho"]), share, pass_every)[0])
    out: Record = {
        "polish_gain_per_cell": _mean_se(gains),
        "setpoints": total,
        "setpoints_stable": stable,
    }
    if rhos:
        out["rho_setpoints"] = {
            "median": float(np.median(rhos)),
            "p10": float(np.percentile(rhos, 10)),
            "p90": float(np.percentile(rhos, 90)),
        }
    if lows:
        out["kappa_low_setpoints_median"] = float(np.median(lows))
    return out


STREAM_MIDDLE = 132.0


def _coupled(raw: Path) -> Record:
    """The coupled transients of ``scripts/p2b_controls.py``, by pass period: 1 - kappa."""
    path = raw / "E3b" / "P2b_coupled.json"
    if not path.exists():
        return {}
    by_period: Record = defaultdict(list)
    for record in _load(path):
        by_period[int(record["pass_every"])].append(1 - record["kappa"])
    return {period: {"one_minus_kappa": _mean_se(values)} for period, values in by_period.items()}


def _p2b_controls(
    y: np.ndarray, x: np.ndarray, z: np.ndarray, plateaus: list[tuple[float, float]], ref: float
) -> Record:
    """Added after the freeze, read by no verdict: two controls of P2b on the records of E3b.

    The instrumental variable: ``e_{b-2}`` stands for ``e_{b-1}`` (just identified), which
    removes the attenuation of the slope if the errors on e are independent from one
    setpoint to the next. The bound of statement 3b: the plateau of e over the second half
    against ``mean(delta) / (1 - kappa_ref^6)``, per run.
    """
    out: Record = {}
    if y.size >= 3:
        beta = np.linalg.solve(z.T @ x, z.T @ y)
        step = float(beta[0])
        kappa = step ** (1 / 6) if step > 0 else float("nan")
        out["kappa_iv"] = kappa
        out["kappa_iv_step6"] = step
        out["ratio_iv"] = (1 - kappa) / ref if np.isfinite(kappa) and ref > 0 else float("nan")
    if plateaus and ref > 0:
        shrink = 1 - (1 - ref) ** 6
        bounds = [move / shrink for _, move in plateaus]
        out["plateau"] = _mean_se([e for e, _ in plateaus])
        out["bound"] = _mean_se(bounds)
        out["runs_under_bound"] = sum(e <= b for (e, _), b in zip(plateaus, bounds, strict=True))
        out["runs"] = len(plateaus)
    return out


def report_e3b(raw: Path) -> Record:
    out: Record = {}
    groups: Record = defaultdict(list)
    replays: Record = defaultdict(list)
    for job in _jobs(raw, "E3b"):
        spec = _load(job / "job.json")
        for variant in ("exact", "stored", "stored-engine"):
            path = job / f"{variant}.json"
            if path.exists():
                groups[(spec["pass_every"], variant)].append((spec["seed"], _run(path)))
        if (job / "replay.json").exists():
            replays[spec["pass_every"]].append(_load(job / "replay.json"))
    coupled = _coupled(raw)
    for (pass_every, variant), runs in sorted(groups.items()):
        rows_y, rows_x, slopes, e_means = [], [], [], []
        iv_y, iv_x, iv_z, plateaus, growth = [], [], [], [], []
        flagged = 0
        for _, run in runs:
            batches, e, delta, usable, _ = _setpoints(run)
            flagged += int((~usable).sum())
            for k in range(1, e.size):
                if usable[k] and usable[k - 1] and np.isfinite(delta[k]):
                    rows_y.append(e[k])
                    rows_x.append([e[k - 1], delta[k], 1.0])
                    if k >= 2 and usable[k - 2]:
                        iv_y.append(e[k])
                        iv_x.append([e[k - 1], delta[k], 1.0])
                        iv_z.append([e[k - 2], delta[k], 1.0])
            half = batches > batches.max() / 2
            if half.sum() >= 3:
                slopes.append(float(np.polyfit(batches[half], e[half], 1)[0]))
            e_means.append(float(np.mean(e[half])))
            # Growth of the shown cells per batch over the second half: a gap in shares is
            # diluted by it, on top of the contraction of the visits and passes.
            cells = np.array([p["cells"] for p in run["setpoints"]], dtype=np.float64)
            times = np.array([p["time"] for p in run["setpoints"]], dtype=np.float64)
            later = times >= STREAM_MIDDLE - 1e-9
            if later.sum() >= 2:
                span = times[later][-1] - times[later][0]
                growth.append(float(np.log(cells[later][-1] / cells[later][0]) / span))
            moves = delta[half & usable & np.isfinite(delta)]
            if moves.size:
                plateaus.append((float(np.mean(e[half & usable])), float(np.mean(moves))))
        x, y = np.array(rows_x), np.array(rows_y)
        coef = np.linalg.lstsq(x, y, rcond=None)[0] if y.size >= 3 else np.full(3, np.nan)
        kappa_step = float(coef[0])
        kappa = kappa_step ** (1 / 6) if kappa_step > 0 else float("nan")
        slope, slope_se, _ = _mean_se(slopes)
        t = (
            slope / slope_se
            if slope_se and np.isfinite(slope_se) and slope_se > 0
            else float("nan")
        )
        reference = [1 - r["kappa"] for r in replays[pass_every]]
        ref, _ref_se, _ = _mean_se(reference)
        ratio = (1 - kappa) / ref if np.isfinite(kappa) and ref > 0 else float("nan")
        line: Record = {
            "kappa": kappa,
            "kappa_step6": kappa_step,
            "a": float(coef[1]),
            "c": float(coef[2]),
            "points": int(y.size),
            "left_out": flagged,
            "slope_second_half": slope,
            "slope_t": t,
            "one_minus_kappa_reference": ref,
            "ratio_to_reference": ratio,
            "e_mean_second_half": _mean_se(e_means),
            "controls": _controls([run for _, run in runs]),
            "descriptive": _descriptive([run for _, run in runs], pass_every),
        }
        line["controls_after_freeze"] = _p2b_controls(
            np.array(iv_y), np.array(iv_x), np.array(iv_z), plateaus, ref
        )
        if variant == "exact" and pass_every in coupled:
            line["controls_after_freeze"]["coupled"] = coupled[pass_every]
        low = line["descriptive"].get("kappa_low_setpoints_median", float("nan"))
        if growth:
            line["controls_after_freeze"]["growth"] = _mean_se(growth)
            line["controls_after_freeze"]["linear_plus_growth"] = (1 - low) + float(np.mean(growth))
        line["descriptive"]["ratio_to_kappa_low_setpoints"] = (
            (1 - kappa) / (1 - low)
            if np.isfinite(kappa) and np.isfinite(low) and low < 1
            else float("nan")
        )
        line["stability_holds"] = bool(
            np.isfinite(t) and t < 2 and np.isfinite(kappa) and kappa < 1 and line["a"] > 0
        )
        if variant != "stored-engine":
            if (
                (np.isfinite(t) and t >= 2)
                or (np.isfinite(kappa) and kappa >= 1)
                or (np.isfinite(ratio) and not 1 / 3 <= ratio <= 3)
            ):
                verdict = "refuted"
            elif t < 2 and kappa < 1 and line["a"] > 0 and 0.5 <= ratio <= 2:
                verdict = "confirmed"
            else:
                verdict = "inconclusive"
            if not line["controls"]["ok"] and verdict != "refuted":
                verdict = "inconclusive"
            line["verdict"] = verdict
        out[f"R{pass_every}-{variant}"] = line
    out["replay"] = {
        f"R{r}": {
            "one_minus_kappa": _mean_se([1 - x["kappa"] for x in values]),
            "r": _mean_se([x["r"] for x in values]),
            "r_low": _mean_se([x["r_low"] for x in values]),
            "rho": _mean_se([x["rho"] for x in values]),
            "stable_share": float(np.mean([x["stable"] for x in values])),
            "f_bar": _mean_se([x["f_bar"] for x in values]),
        }
        for r, values in replays.items()
    }
    verdicts = [v["verdict"] for v in out.values() if isinstance(v, dict) and "verdict" in v]
    out["P2b_verdict"] = (
        "refuted"
        if "refuted" in verdicts
        else "confirmed"
        if verdicts and all(v == "confirmed" for v in verdicts)
        else "inconclusive"
    )
    return out


def report_e4(raw: Path) -> Record:
    out: Record = {}
    errors: Record = defaultdict(dict)
    truth_tv: Record = defaultdict(list)
    members: Record = defaultdict(dict)
    regret: Record = defaultdict(dict)
    runs_by_floor: Record = defaultdict(list)
    for job in _jobs(raw, "E4"):
        spec = _load(job / "job.json")
        for path in sorted(job.glob("floor-*.json")):
            floor = float(path.stem.split("-", 1)[1])
            run = _run(path)
            e = np.array([p["e"] for p in run["setpoints"] if not p["flagged"]])
            errors[(spec["share"], floor)][spec["seed"]] = (
                float(e.mean()) if e.size else float("nan")
            )
            truth_tv[(spec["share"], floor)].append(run["checkpoints"][-1]["tables_warm"])
            # Exploratory (PREDICTIONS.md): the error to the truth, which carries the lag of
            # the data themselves: memberships at the last checkpoint, prequential regret
            # per batch over the drift.
            members[(spec["share"], floor)][spec["seed"]] = run["checkpoints"][-1]["members_warm"]
            regret[(spec["share"], floor)][spec["seed"]] = float(
                np.mean(
                    [
                        b["score_truth"] - b["score"]
                        for b in run["batches"]
                        if b["time"] > STREAM_MIDDLE + 1e-9
                    ]
                )
            )
            runs_by_floor[(spec["share"], floor)].append(run)
    if not errors:
        return out
    shares = sorted({s for s, _ in errors})
    floors = sorted({f for _, f in errors})
    table: Record = {}
    best: Record = {}
    for share in shares:
        row = {}
        for floor in floors:
            row[str(floor)] = _mean_se(list(errors[(share, floor)].values()))
        table[str(share)] = row
        best[share] = min(floors, key=lambda f: row[str(f)][0])

    def paired(share: float, a: float, b: float) -> tuple[float, float]:
        first, second = errors[(share, a)], errors[(share, b)]
        mean, se, _ = _mean_se([second[s] - first[s] for s in first if s in second])
        return mean, se

    out["P3_table"] = table
    out["P3_best"] = {str(k): v for k, v in best.items()}
    drift_shares = [s for s in shares if s > 0]
    ends = (floors[0], floors[-1])
    checks: Record = {}
    no_drift = 0.0 if 0.0 in shares else None
    if no_drift is not None:
        best0 = best[0.0]
        gap, gap_se = paired(0.0, best0, floors[0])  # e(none) - e(best)
        checks["delta0_none_minus_best"] = (gap, gap_se)
    interior_ok = []
    for share in drift_shares[1:]:
        b = best[share]
        beats = [paired(share, b, end) for end in ends]
        checks[f"share{share}_best_minus_ends"] = beats
        interior_ok.append(b not in ends and all(m > 2 * se for m, se in beats))
    best_sequence = [best[s] for s in drift_shares]
    monotone = all(a <= b for a, b in itertools.pairwise(best_sequence))
    increasing_everywhere = all(
        all(
            table[str(s)][str(a)][0] < table[str(s)][str(b)][0]
            for a, b in itertools.pairwise(floors)
        )
        for s in drift_shares
    )
    checks["best_sequence"] = best_sequence
    out["P3_checks"] = checks
    controls = _controls([run for runs in runs_by_floor.values() for run in runs])
    out["P3_controls"] = controls

    def to_none(values: Record, share: float, floor: float) -> Record:
        base, other = values[(share, floors[0])], values[(share, floor)]
        mean, se, _ = _mean_se([other[s] - base[s] for s in base if s in other])
        return {"mean": _mean_se(list(other.values()))[0], "minus_none": (mean, se)}

    out["P3_truth_members"] = {
        str(s): {str(f): to_none(members, s, f) for f in floors} for s in shares
    }
    out["P3_regret"] = {str(s): {str(f): to_none(regret, s, f) for f in floors} for s in shares}
    # Read by no verdict: where the control of the polish fails, and whether the batch was
    # already flagged (left out of e).
    out["P3_controls_failed"] = [
        {"share": share, "floor": floor, "time": p["time"], "e": p["e"]}
        | {"e_full": p["e_full"], "gap": p["full_gap"], "flagged": bool(p["flagged"])}
        for (share, floor), runs in sorted(runs_by_floor.items())
        for run in runs
        for p in run["setpoints"]
        if p.get("full_gap", 0.0) > 0.2
    ]
    zero_ok = (
        no_drift is not None
        and checks["delta0_none_minus_best"][0] <= 2 * checks["delta0_none_minus_best"][1]
    )
    if increasing_everywhere or not zero_ok:
        verdict = "refuted"
    elif zero_ok and interior_ok and all(interior_ok) and monotone:
        verdict = "confirmed"
    else:
        verdict = "inconclusive"
    if not controls["ok"] and verdict != "refuted":
        verdict = "inconclusive"
    out["P3_verdict"] = verdict
    out["P3_truth_tv"] = {f"{s}-{f}": _mean_se(v) for (s, f), v in truth_tv.items()}
    out["P3_polish_gain"] = {
        f"{s}-{f}": _mean_se(
            [
                float(np.mean([_gain(p) for p in run["setpoints"] if not p["flagged"]]))
                for run in v
                if any(not p["flagged"] for p in run["setpoints"])
            ]
        )
        for (s, f), v in runs_by_floor.items()
    }
    return out


def report_e7(raw: Path) -> Record:
    out: Record = {}
    during: Record = defaultdict(dict)
    labels: Record = defaultdict(dict)
    polish_gain: Record = defaultdict(dict)
    gap: Record = defaultdict(dict)
    runs: Record = defaultdict(list)
    failed: Record = defaultdict(list)
    for job in _jobs(raw, "E7"):
        spec = _load(job / "job.json")
        order = "sorted" if spec["sorted"] else "random"
        for variant in ("exact", "stored"):
            run = _run(job / f"{variant}.json")
            runs[variant].append(run)
            # Read by no verdict: where the control of the polish fails, and which way.
            failed[variant] += [
                {"order": order, "seed": spec["seed"], "time": p["time"], "e": p["e"]}
                | {"e_full": p["e_full"], "gap": p["full_gap"]}
                for p in run["setpoints"]
                if p.get("full_gap", 0.0) > 0.2
            ]
            points = [p for p in run["setpoints"] if p["time"] <= 120.0 + 1e-9 and not p["flagged"]]
            during[(variant, order)][spec["seed"]] = float(np.mean([p["e"] for p in points]))
            polish_gain[(variant, order)][spec["seed"]] = float(np.mean([_gain(p) for p in points]))
            labels[(variant, order)][spec["seed"]] = sum(
                bool(b.get("label_change")) for b in run["batches"] if b["time"] <= 120.0 + 1e-9
            )
            at = float(run["plan"]["checkpoint_times"][0])
            check = next(c for c in run["checkpoints"] if abs(c["time"] - at) < 1e-6)
            point = next(p for p in run["setpoints"] if abs(p["time"] - at) < 1e-6)
            gap[(variant, order)][spec["seed"]] = (
                check["objective_per_cell_cold"] - point["objective_per_cell_pol"]
            )
    if not during:
        return out
    verdicts = {}
    for variant in ("exact", "stored"):
        sorted_e, random_e = during[(variant, "sorted")], during[(variant, "random")]
        diff, se, _ = _mean_se([sorted_e[s] - random_e[s] for s in sorted_e if s in random_e])
        line: Record = {
            "e_sorted": _mean_se(list(sorted_e.values())),
            "e_random": _mean_se(list(random_e.values())),
            "difference": (diff, se),
            "label_changes_sorted": _mean_se(list(labels[(variant, "sorted")].values())),
            "label_changes_random": _mean_se(list(labels[(variant, "random")].values())),
            "gap_sorted": _mean_se(list(gap[(variant, "sorted")].values())),
            "gap_random": _mean_se(list(gap[(variant, "random")].values())),
            "share_worse_sorted": float(
                np.mean([g > 0.01 for g in gap[(variant, "sorted")].values()])
            ),
            "share_worse_random": float(
                np.mean([g > 0.01 for g in gap[(variant, "random")].values()])
            ),
            "controls": _controls(runs[variant]),
            "controls_failed": failed[variant],
            "polish_gain_sorted": _mean_se(list(polish_gain[(variant, "sorted")].values())),
            "polish_gain_random": _mean_se(list(polish_gain[(variant, "random")].values())),
        }
        if abs(diff) <= se:
            verdict = "refuted"
        elif diff > 2 * se:
            verdict = "confirmed"
        else:
            verdict = "inconclusive"
        line["verdict_before_controls"] = verdict
        if not line["controls"]["ok"] and verdict != "refuted":
            verdict = "inconclusive"
        line["verdict"] = verdict
        verdicts[variant] = verdict
        out[variant] = line
    values = set(verdicts.values())
    out["P7_verdict"] = (
        values.pop()
        if len(values) == 1
        else "mixed: " + ", ".join(f"{k} {v}" for k, v in verdicts.items())
    )
    return out


def _readings(summary: Record) -> dict[str, str]:
    """What a verdict leaves out, when the records show it: written by no rule of the
    protocol, only from conditions on the records."""
    out: dict[str, str] = {}
    e3b = summary.get("E3b", {})
    lines = [v for k, v in e3b.items() if isinstance(v, dict) and "verdict" in v]
    if (
        lines
        and all(v.get("stability_holds") for v in lines)
        and all(
            c.get("runs_under_bound") == c.get("runs")
            for c in (v.get("controls_after_freeze", {}) for v in lines)
        )
        and e3b.get("P2b_verdict") == "refuted"
    ):
        out["P2b"] = (
            "stability holds everywhere (no drift, κ̂ < 1, a > 0) and the plateau stays under "
            "the bound; the refutation bears on κ̂ from the regression of a norm on its lag, "
            "which measures how long the norm persists, not the contraction of the state "
            "(see the controls of P2b: coupled transient)"
        )
    e4 = summary.get("E4", {})
    table = e4.get("P3_table", {})
    if (
        table
        and e4.get("P3_verdict") == "refuted"
        and all(
            max(v[0] for v in row.values()) - min(v[0] for v in row.values())
            < 0.05 * min(v[0] for v in row.values())
            for row in table.values()
        )
    ):
        out["P3"] = (
            "e is flat in γ_min at every drift (within 5 %); refuted because the floor helps a "
            "little without drift. A visit re-reads every cell of the member, so the floor "
            "forgets old E steps, not old votes: the drift lives in the data, out of its reach"
        )
    e7 = summary.get("E7", {})
    variants = [e7[k] for k in ("exact", "stored") if isinstance(e7.get(k), dict)]
    if variants and all(
        v.get("verdict") == "inconclusive"
        and v.get("verdict_before_controls") == "confirmed"
        and v.get("controls_failed")
        and all(p["e"] < p["e_full"] for p in v["controls_failed"])
        for v in variants
    ):
        out["P7"] = (
            "inconclusive (instrument): effect in the predicted direction, underestimated by "
            "the instrument where its control fails"
        )
    return out


def _markdown(summary: Record) -> str:
    lines = ["# Results of the protocol", ""]
    lines.append("Generated by `scripts/report.py` from the raw records; every number is in")
    lines.append(
        "`summary.json`. Verdicts by the thresholds of PREDICTIONS.md, read as PROTOCOL.md says."
    )
    lines.append("")
    verdicts = [
        (
            "P1",
            summary.get("P1_verdict", "n/a")
            + (
                f" (first instrument); {summary['P1_verdict_deviation_1']} after deviation 1"
                if "P1_verdict_deviation_1" in summary
                else ""
            ),
        ),
        ("P2a", summary.get("E2", {}).get("P2a_verdict", "n/a")),
        ("P2b", summary.get("E3b", {}).get("P2b_verdict", "n/a")),
        ("P3", summary.get("E4", {}).get("P3_verdict", "n/a")),
        (
            "P4 (a, b, c)",
            ", ".join(f"{k} {v}" for k, v in summary.get("E3a", {}).get("P4_verdicts", {}).items())
            or "n/a",
        ),
        ("P5", summary.get("E3a", {}).get("P5_verdict", "n/a")),
        ("P6", summary.get("E2", {}).get("P6_verdict", "n/a")),
        ("P7", summary.get("E7", {}).get("P7_verdict", "n/a")),
    ]
    readings = _readings(summary)
    lines += ["| Prediction | Verdict | Reading, by no rule |", "| --- | --- | --- |"]
    lines += [f"| {name} | {verdict} | {readings.get(name, '')} |" for name, verdict in verdicts]
    lines.append("")
    e2 = summary.get("E2", {})
    if e2.get("P2a"):
        lines += ["## P2a and P6: fixed table (E2)", ""]
        lines += [
            "| Configuration | seeds (stable ρ̂) | ρ̂ | f̄ | κ_low | κ_high | κ̂ | κ̂ (periods) | r | r_low |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for key, line in e2["P2a"].items():
            lines.append(
                f"| {key} | {line['seeds_stable']}/{line['seeds']} | {_fmt(line['rho'])} | "
                f"{_fmt(line['f_bar'], 3)} | {_fmt(line['kappa_low'], 5)} | {_fmt(line['kappa_high'], 5)} | "
                f"{_fmt(line['kappa'], 5)} | {_fmt(line['kappa_period'], 5)} | {_fmt(line['r'], 3)} ± {_fmt(line['r_se'], 2)} | "
                f"{_fmt(line['r_low'], 3)} |"
            )
        lines.append("")
        lines += [
            "| Shown cells per member | 1 − ρ̂ (exact M) | 1 − κ̂ | 1 − ρ̂ (engine's M) | stable share |",
            "| --- | --- | --- | --- | --- |",
        ]
        for cells, line in e2["P6"].items():
            r, k, g = line["one_minus_rho"], line["one_minus_kappa"], line["one_minus_rho_engine"]
            lines.append(
                f"| {cells} | {_fmt(r[0])} ± {_fmt(r[1], 2)} | {_fmt(k[0])} ± {_fmt(k[1], 2)} | "
                f"{_fmt(g[0])} ± {_fmt(g[1], 2)} | {_fmt(line['stable_share'], 2)} |"
            )
        lines.append("")
        p1 = e2["P1_fixed"]
        lines.append(
            f"P1 on the fixed table: {p1['runs']} runs, {p1['steps']} steps, {p1['decreases']} "
            f"decreases beyond 1e-9 |F|, worst relative change {_fmt(p1['worst'], 3)}."
        )
        lines.append("")
    e3a = summary.get("E3a", {})
    if e3a.get("P5"):
        energy = e3a["P1_stream"]
        lines += ["## P1, P4, P5: the stream S0 (E3a)", ""]
        lines.append(
            f"P1 on the stream (ΔF_algo): {energy['batches']} batches, {energy['decreases']} "
            f"decreases beyond 1e-9 |F|, worst relative change {_fmt(energy['worst'], 3)}."
        )
        again = e3a.get("P1_stream_remeasured")
        if again:
            lines.append("")
            lines.append(
                f"Measured again after deviation 1 (members without cells counted at their "
                f"arrival): {again['streams']} streams, {again['batches']} batches, "
                f"{again['decreases']} decreases, smallest change {_fmt(again['worst'], 3)} |F|; "
                f"the estimator ends within {_fmt(again['trajectory_gap'], 2)} of the records."
            )
        lines.append("")
        lines += [
            "| Variant | target zeros | spurious | between | persistence | TV warm / TV cold |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for key, line in sorted(e3a["P4"].items()):
            ratio = e3a["P5"].get(key, (float("nan"), float("nan"), 0))
            lines.append(
                f"| {key} | {_fmt(line['zeros_target'][0], 3)} | {_fmt(line['zeros_spurious'][0], 3)} | "
                f"{_fmt(line['zeros_between'][0], 3)} | {_fmt(line['persistence'], 3)} | "
                f"{_fmt(ratio[0], 3)} ± {_fmt(ratio[1], 2)} |"
            )
        lines.append("")
        lines.append("Zeros are per checkpoint, mean over seeds.")
        lines.append("")
        weighted = e3a.get("P5_weighted") or {}
        if weighted:
            lines += [
                "Read by no verdict (asked after the freeze, once E3a had been read): the TV of P5",
                "is the plain mean over the Q × L co-clusters. Weighted by the mass of the",
                "co-clusters, under the truth (the same weights for warm and cold) or under the fit",
                "itself (no weight for a co-cluster the fit leaves empty), the ratios become:",
                "",
                "| Variant | plain | weighted by the truth | weighted by the fit |",
                "| --- | --- | --- | --- |",
            ]
            for key, line in sorted(weighted["ratios"].items()):
                lines.append(
                    f"| {key} | {_fmt(line['plain'][0], 3)} ± {_fmt(line['plain'][1], 2)} | "
                    f"{_fmt(line['weighted'][0], 3)} ± {_fmt(line['weighted'][1], 2)} | "
                    f"{_fmt(line['weighted_own'][0], 3)} ± {_fmt(line['weighted_own'][1], 2)} |"
                )
            rule = weighted["rule"]
            lines += [
                "",
                f"The rule of P5 would read {rule['plain']} (plain), {rule['weighted']} (weighted "
                f"by the truth), {rule['weighted_own']} (weighted by the fit). The cold refits of "
                f"the last checkpoint, computed again, give the recorded TV within "
                f"{_fmt(weighted['reproduced_within'], 2)}.",
                "",
            ]
        edges = e3a.get("edges") or {}
        if edges:
            lines += [
                "Edges of the domain at 216 h (final states; runs with at least one co-cluster",
                "there): a vote rate at the floor 1e-6 or the ceiling 1 − 1e-6 of the engine, a",
                "spread at its floor 0.3.",
                "",
                "| Variant | runs | vote rate at the floor | at the ceiling | spread at the floor |",
                "| --- | --- | --- | --- | --- |",
            ]
            for key, line in sorted(edges.items()):
                lines.append(
                    f"| {key} | {line.get('runs', 0)} | {line.get('runs_vote_rate_floor', 0)} | "
                    f"{line.get('runs_vote_rate_ceiling', 0)} | {line.get('runs_spread_floor', 0)} |"
                )
            lines += [
                "",
                "A co-cluster without votes leaves its latent mean and spread free: J is flat in",
                "that direction, and the floors of the engine keep the state in a compact set, as",
                "the projection or truncation of stochastic approximation does (β > 1 plays the",
                "part of the prior). The TV of P5 is taken on the laws of a cell, where that free",
                "mean weighs at most its vote rate.",
                "",
            ]
    e3b = summary.get("E3b", {})
    if e3b:
        lines += ["## P2b: input-to-state stability (E3b)", ""]
        lines += [
            "| Configuration | κ̂ | a | c | slope t | 1 − κ̂ / reference | mean e (2nd half) | control | verdict |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for key, line in e3b.items():
            if not isinstance(line, dict) or "kappa" not in line:
                continue
            lines.append(
                f"| {key} | {_fmt(line['kappa'], 5)} | {_fmt(line['a'], 3)} | {_fmt(line['c'], 3)} | "
                f"{_fmt(line['slope_t'], 3)} | {_fmt(line['ratio_to_reference'], 3)} | "
                f"{_fmt(line['e_mean_second_half'][0], 3)} | {_fmt(line['controls']['max_gap'], 2)} | "
                f"{line.get('verdict', 'exploratory')} |"
            )
        lines.append("")
        lines += [
            "Read next to e, by no verdict (asked after the freeze): the J gain of polishing per",
            "shown cell (small: the warm state sits on a flat stretch of J, slow but harmless),",
            "the rate ρ̂ of the stable setpoints of the second half, and the bound κ_low that",
            "their median gives with the share of cells visited.",
            "",
            "| Configuration | J gain per cell | stable setpoints | ρ̂ median [p10, p90] | κ_low (setpoints) | 1 − κ̂ / 1 − κ_low |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for key, line in e3b.items():
            if not isinstance(line, dict) or "descriptive" not in line:
                continue
            d = line["descriptive"]
            rho = d.get("rho_setpoints", {})
            lines.append(
                f"| {key} | {_fmt(d['polish_gain_per_cell'][0], 4)} ± {_fmt(d['polish_gain_per_cell'][1], 2)} | "
                f"{d['setpoints_stable']}/{d['setpoints']} | {_fmt(rho.get('median', float('nan')), 4)} "
                f"[{_fmt(rho.get('p10', float('nan')), 4)}, {_fmt(rho.get('p90', float('nan')), 4)}] | "
                f"{_fmt(d.get('kappa_low_setpoints_median', float('nan')), 5)} | "
                f"{_fmt(d['ratio_to_kappa_low_setpoints'], 3)} |"
            )
        lines.append("")
    if e3b:
        rows = [
            (key, line)
            for key, line in e3b.items()
            if isinstance(line, dict) and "controls_after_freeze" in line
        ]
        if rows:
            lines += [
                "Controls of P2b asked after E3b had been read, by no verdict: the ratio",
                "(1 − κ̂) / (1 − κ_ref) by the regression of the verdict (OLS), with e two setpoints",
                "back as an instrument for e one setpoint back (IV), and, for EXACT, from two",
                "copies of the estimator restarted at 132 h, one perturbed, that see the same",
                "batches (coupled: no polishing, no plateau); then the plateau of e over the",
                "second half against the bound mean(δ) / (1 − κ_ref^6) of statement 3b.",
                "κ_low + growth: 1 − κ_low of the setpoints plus the growth per batch of the shown",
                "cells over the second half, which dilutes a gap measured in shares.",
                "The slope of a norm on its lag measures how long the norm persists, not the",
                "contraction of the state (PROTOCOL.md, added after the freeze): the coupled",
                "column is the one that measures the contraction.",
                "",
                "| Configuration | OLS | IV | coupled | κ_low + growth | plateau of e | bound | runs under the bound |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            for key, line in rows:
                c = line["controls_after_freeze"]
                ref = line["one_minus_kappa_reference"]
                pair = c.get("coupled", {}).get("one_minus_kappa")
                coupled_text = (
                    f"{_fmt(pair[0] / ref, 3)} ± {_fmt(pair[1] / ref, 2)}" if pair else ""
                )
                plateau, bound = c.get("plateau"), c.get("bound")
                lines.append(
                    f"| {key} | {_fmt(line['ratio_to_reference'], 3)} | "
                    f"{_fmt(c.get('ratio_iv', float('nan')), 3)} | {coupled_text} | "
                    f"{_fmt(c.get('linear_plus_growth', float('nan')) / ref, 3)} | "
                    f"{_fmt(plateau[0], 3) if plateau else ''} | {_fmt(bound[0], 3) if bound else ''} | "
                    f"{c.get('runs_under_bound', '')}/{c.get('runs', '')} |"
                )
            lines.append("")
    e4 = summary.get("E4", {})
    if e4.get("P3_table"):
        lines += ["## P3: the floor on the member step under drift (E4)", ""]
        floors = list(next(iter(e4["P3_table"].values())).keys())
        lines += [
            "| Drift share | " + " | ".join(f"γ_min = {f}" for f in floors) + " |",
            "| --- |" + " --- |" * len(floors),
        ]
        for share, row in e4["P3_table"].items():
            lines.append(
                f"| {share} | "
                + " | ".join(f"{_fmt(row[f][0], 3)} ± {_fmt(row[f][1], 2)}" for f in floors)
                + " |"
            )
        lines.append("")
        checks = e4.get("P3_checks", {})
        if checks:
            best = ", ".join(f"{s}: {b}" for s, b in e4.get("P3_best", {}).items())
            lines.append(f"Best γ_min by drift share: {best}.")
            if "delta0_none_minus_best" in checks:
                gap, se = checks["delta0_none_minus_best"]
                lines.append(
                    f"Without drift, e(none) − e(best), paired by seed: {_fmt(gap, 3)} ± {_fmt(se, 2)}."
                )
            for key, value in checks.items():
                if key.endswith("_best_minus_ends"):
                    share = key.removeprefix("share").removesuffix("_best_minus_ends")
                    ends = "; ".join(f"{_fmt(m, 3)} ± {_fmt(s, 2)}" for m, s in value)
                    lines.append(f"Share {share}, e(end) − e(best) for none and 0.2: {ends}.")
            c = e4.get("P3_controls", {})
            lines.append(
                f"Control of the polish {'passed' if c.get('ok') else 'failed'} "
                f"({c.get('count', 0)} setpoints, largest gap {_fmt(c.get('max_gap', float('nan')), 2)})."
            )
            for point in e4.get("P3_controls_failed", []):
                lines.append(
                    f"  - failed control: share {point['share']}, γ_min {point['floor']}, "
                    f"{point['time']:g} h: e {_fmt(point['e'], 3)} by Aitken, "
                    f"{_fmt(point['e_full'], 3)} fully polished"
                    + (" (batch flagged, left out of e)." if point["flagged"] else ".")
                )
            lines.append("")
        for key, title in (
            ("P3_truth_members", "TV of the memberships to the truth at 216 h"),
            ("P3_regret", "prequential regret per batch from 132 h"),
        ):
            values = e4.get(key, {})
            if not values:
                continue
            lines += [
                f"Exploratory, the error to the truth: {title}, mean, and minus none paired by seed:",
                "",
                "| Drift share | " + " | ".join(f"γ_min = {f}" for f in floors) + " |",
                "| --- |" + " --- |" * len(floors),
            ]
            for share, row in values.items():
                lines.append(
                    f"| {share} | "
                    + " | ".join(
                        f"{_fmt(row[f]['mean'], 4)} ({_fmt(row[f]['minus_none'][0], 2)} ± "
                        f"{_fmt(row[f]['minus_none'][1], 2)})"
                        for f in floors
                    )
                    + " |"
                )
            lines.append("")
        gains = e4.get("P3_polish_gain", {})
        if gains:
            lines += [
                "J gain of polishing per shown cell, read next to e by no verdict:",
                "",
                "| Drift share | " + " | ".join(f"γ_min = {f}" for f in floors) + " |",
                "| --- |" + " --- |" * len(floors),
            ]
            for share in e4["P3_table"]:
                cells = [gains.get(f"{share}-{f}", (float("nan"), float("nan"), 0)) for f in floors]
                lines.append(
                    f"| {share} | "
                    + " | ".join(f"{_fmt(c[0], 4)} ± {_fmt(c[1], 2)}" for c in cells)
                    + " |"
                )
            lines.append("")
    e7 = summary.get("E7", {})
    if e7.get("exact"):
        lines += ["## P7: arrival order (E7)", ""]
        lines += [
            "| Variant | e sorted | e random | J gain of polishing sorted / random | label changes sorted / random | J gap sorted / random | verdict |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for variant in ("exact", "stored"):
            line = e7[variant]
            lines.append(
                f"| {variant} | {_fmt(line['e_sorted'][0], 3)} | {_fmt(line['e_random'][0], 3)} | "
                f"{_fmt(line['polish_gain_sorted'][0], 4)} / {_fmt(line['polish_gain_random'][0], 4)} | "
                f"{_fmt(line['label_changes_sorted'][0], 3)} / {_fmt(line['label_changes_random'][0], 3)} | "
                f"{_fmt(line['gap_sorted'][0], 3)} / {_fmt(line['gap_random'][0], 3)} | {line['verdict']} |"
            )
        lines.append("")
        for variant in ("exact", "stored"):
            line = e7[variant]
            diff, se = line["difference"]
            lines.append(
                f"{variant}: e sorted minus e random, paired by seed, {_fmt(diff, 3)} ± {_fmt(se, 2)}; "
                f"seeds in a worse local maximum at the measure (J gap above 0.01 per cell) "
                f"{line['share_worse_sorted']:.0%} sorted, {line['share_worse_random']:.0%} random; "
                f"control of the polish {'passed' if line['controls']['ok'] else 'failed'} "
                f"({line['controls']['count']} setpoints, largest gap {_fmt(line['controls']['max_gap'], 2)})."
            )
            for point in line.get("controls_failed", []):
                lines.append(
                    f"  - failed control: {point['order']}, seed {point['seed']}, {point['time']:g} h: "
                    f"e {_fmt(point['e'], 3)} by Aitken, {_fmt(point['e_full'], 3)} fully polished."
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    summary: Record = {
        "E2": report_e2(arguments.raw),
        "E3a": report_e3a(arguments.raw),
        "E3b": report_e3b(arguments.raw),
        "E4": report_e4(arguments.raw),
        "E7": report_e7(arguments.raw),
    }
    fixed = summary["E2"].get("P1_fixed", {})
    stream = summary["E3a"].get("P1_stream", {})
    if fixed and stream:
        summary["P1_verdict"] = (
            "confirmed" if fixed["decreases"] == 0 and stream["decreases"] == 0 else "refuted"
        )
        again = summary["E3a"].get("P1_stream_remeasured")
        if again:
            # Deviation 1 of PROTOCOL.md: the instrument counts members without cells at
            # their arrival.
            summary["P1_verdict_deviation_1"] = (
                "confirmed" if fixed["decreases"] == 0 and again["decreases"] == 0 else "refuted"
            )
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    (arguments.out / "REPORT.md").write_text(_markdown(summary))
    print(_markdown(summary))


if __name__ == "__main__":
    main()
