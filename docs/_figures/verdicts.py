# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Draw the figures of the pages on the triangle of verdicts.

Every position, verdict and certainty on these figures is computed by the engine
(:func:`~civiqhub_selene.ordinal.place`, :class:`~civiqhub_selene.ordinal.VerdictTriangle`,
:func:`~civiqhub_selene.ordinal.verdicts.leik_weights`); the script only draws them. The
votes are synthetic, drawn from a generator with a fixed seed. Each figure is written
twice, for the light and the dark theme of the site, under ``docs/_static/verdicts/``.

Run it from the root of the repository, with the ``viz`` extra installed::

    python docs/_figures/verdicts.py

The figures are committed; run the script again when the engine or a figure changes.
"""

import math
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

from civiqhub_selene.ordinal import (
    Histograms,
    VerdictRule,
    VerdictTriangle,
    VoteCounts,
    place,
)
from civiqhub_selene.ordinal.verdicts import leik_weights

OUT = Path(__file__).resolve().parents[1] / "_static" / "verdicts"
SEED = 20261203
H = math.sqrt(3) / 2
MINUS = "\N{MINUS SIGN}"
SCORES = (f"{MINUS}2", f"{MINUS}1", "0", "+1", "+2")

# The colours of the verdicts, shared with the interface and the poster of SELENE.
DEBATE = "#9B5DE5"
REJECT = "#D97858"
ADOPT = "#285786"
NEUTRAL = "#5E6674"
GINI = "#2A8A9B"


@dataclass(frozen=True)
class Theme:
    name: str
    ink: str
    muted: str
    line: str
    adopt: str
    debate: str


THEMES = (
    Theme("light", "#020617", "#64748b", "#cbd5e1", ADOPT, DEBATE),
    # On the dark background the blue and the violet are lightened to stay readable.
    Theme("dark", "#FAFAFA", "#a3a3a3", "#525252", "#6E9BD1", "#B98CF0"),
)

COLOUR = {"reject": REJECT, "indifferent": NEUTRAL, "uncertain": NEUTRAL, "waiting": NEUTRAL}


def colour(verdict: str, theme: Theme) -> str:
    if verdict == "adopt":
        return theme.adopt
    if verdict == "debate":
        return theme.debate
    return COLOUR[verdict]


def xy(reject: float, debate: float, adopt: float) -> tuple[float, float]:
    """The point of three weights in the pyramid: reject left, adopt right, debate on top."""
    return adopt + debate / 2, debate * H


def setup(theme: Theme, width: float, height: float, columns: int = 1):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": theme.ink,
            "axes.labelcolor": theme.ink,
            "axes.edgecolor": theme.line,
            "xtick.color": theme.muted,
            "ytick.color": theme.muted,
            "svg.hashsalt": "selene",
        }
    )
    figure, axes = plt.subplots(1, columns, figsize=(width, height))
    figure.patch.set_alpha(0)
    return figure, axes


def save(figure, name: str, theme: Theme) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        OUT / f"{name}-{theme.name}.svg",
        transparent=True,
        bbox_inches="tight",
        dpi=200,
        metadata={"Date": None, "Creator": None},
    )
    plt.close(figure)


def frame(ax, theme: Theme, *, rail: bool = True) -> None:
    ax.add_patch(
        Polygon([(0, 0), (1, 0), (0.5, H)], closed=True, fill=False, ec=theme.line, lw=1.2)
    )
    if rail:
        for k, label in enumerate(SCORES):
            ax.plot([k / 4, k / 4], [0, -0.018], color=theme.muted, lw=0.8)
            ax.text(k / 4, -0.05, label, ha="center", va="top", fontsize=8, color=theme.muted)
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.12, H + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")


def regions(ax, rule: VerdictRule, theme: Theme, alpha: float = 0.13) -> None:
    """Shade the four regions of a rule: debate above τ, the neutral band, adopt, reject."""
    tau, half = rule.debate_threshold, rule.neutral_band / 2
    y = tau * H
    left, right = tau / 2, 1 - tau / 2
    ax.add_patch(Polygon([(left, y), (right, y), (0.5, H)], color=theme.debate, alpha=alpha, lw=0))
    ax.add_patch(
        Polygon(
            [(0, 0), (0.5 - half, 0), (0.5 - half, y), (left, y)], color=REJECT, alpha=alpha, lw=0
        )
    )
    ax.add_patch(
        Polygon(
            [(0.5 + half, 0), (1, 0), (right, y), (0.5 + half, y)],
            color=theme.adopt,
            alpha=alpha,
            lw=0,
        )
    )
    ax.add_patch(
        Polygon(
            [(0.5 - half, 0), (0.5 + half, 0), (0.5 + half, y), (0.5 - half, y)],
            color=NEUTRAL,
            alpha=alpha * 0.8,
            lw=0,
        )
    )
    ax.plot([left, right], [y, y], color=theme.debate, lw=0.9, ls=(0, (4, 3)))
    for x in (0.5 - half, 0.5 + half):
        ax.plot([x, x], [0, y], color=NEUTRAL, lw=0.7, ls=(0, (2, 3)))


def icon_reject(ax, x: float, y: float, r: float, c: str) -> None:
    ax.add_patch(Circle((x, y), r, fill=False, ec=c, lw=1.8))
    d = r * 0.45
    ax.plot([x - d, x + d], [y - d, y + d], color=c, lw=1.8, solid_capstyle="round")
    ax.plot([x - d, x + d], [y + d, y - d], color=c, lw=1.8, solid_capstyle="round")


def icon_adopt(ax, x: float, y: float, r: float, c: str) -> None:
    ax.add_patch(Circle((x, y), r, fill=False, ec=c, lw=1.8))
    ax.plot(
        [x - r * 0.45, x - r * 0.1, x + r * 0.5],
        [y, y - r * 0.38, y + r * 0.4],
        color=c,
        lw=1.8,
        solid_capstyle="round",
        solid_joinstyle="round",
    )


def icon_debate(ax, x: float, y: float, r: float, c: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x - r, y - r * 0.7),
            2 * r,
            1.4 * r,
            boxstyle=f"round,pad=0,rounding_size={r * 0.5}",
            fill=False,
            ec=c,
            lw=1.8,
        )
    )
    ax.add_patch(
        Polygon(
            [
                (x - r * 0.45, y - r * 0.68),
                (x - r * 0.65, y - r * 1.15),
                (x - r * 0.05, y - r * 0.68),
            ],
            closed=False,
            fill=False,
            ec=c,
            lw=1.8,
            joinstyle="round",
        )
    )
    for dx in (-0.45, 0, 0.45):
        ax.add_patch(Circle((x + dx * r, y), r * 0.11, color=c))


def corners(ax, theme: Theme, r: float = 0.045, labels: bool = True) -> None:
    icon_debate(ax, 0.5, H + 0.06, r, theme.debate)
    icon_reject(ax, -0.11, 0.02, r, REJECT)
    icon_adopt(ax, 1.11, 0.02, r, theme.adopt)
    if labels:
        bold = {"weight": "bold", "fontsize": 10}
        ax.text(0.5 + 1.8 * r, H + 0.06, "To debate", va="center", color=theme.debate, **bold)
        ax.text(-0.11, 0.08, "To reject", ha="center", va="bottom", color=REJECT, **bold)
        ax.text(1.11, 0.08, "To adopt", ha="center", va="bottom", color=theme.adopt, **bold)


def synthetic_items() -> Histograms:
    """Twelve items of a synthetic consultation, on the five-score agreement scale."""
    rows = {
        "bike lanes": (2, 3, 6, 25, 44),
        "night buses": (1, 2, 8, 30, 19),
        "parking fee": (40, 22, 6, 4, 3),
        "tower block": (30, 11, 5, 9, 25),
        "school hours": (9, 14, 10, 15, 12),
        "market hall": (3, 5, 31, 6, 4),
        "tree plan": (1, 0, 3, 6, 5),
        "speed limit": (18, 6, 4, 12, 20),
        "car-free day": (5, 9, 9, 18, 11),
        "noise rules": (14, 21, 9, 5, 2),
        "bus fares": (2, 1, 3, 2, 1),
        "library": (0, 1, 4, 22, 30),
    }
    return Histograms(VoteCounts(counts, name=name) for name, counts in rows.items())


def hero(theme: Theme) -> None:
    rule = VerdictRule()
    result = VerdictTriangle().estimate(synthetic_items(), seed=SEED).value
    figure, ax = setup(theme, 6.4, 5.6)
    regions(ax, rule, theme)
    frame(ax, theme)
    corners(ax, theme)
    for item in result.items:
        x, y = xy(*(float(w) for w in item.weights.as_tuple()))
        c = colour(item.call, theme)
        hollow = item.call == "uncertain"
        ax.add_patch(
            Circle(
                (x, y), 0.022, fc="none" if hollow else c, ec=c, lw=1.4, ls="--" if hollow else "-"
            )
        )
    tau = rule.debate_threshold
    ax.text(
        1 - tau / 2 + 0.02, tau * H, f"τ = {tau:.2f}", va="center", fontsize=8, color=theme.debate
    )
    ax.text(0.5, 0.03, "indifferent", ha="center", fontsize=7, color=theme.muted)
    ax.text(
        0.5,
        -0.15,
        "mean position on the agreement scale",
        ha="center",
        fontsize=8,
        color=theme.muted,
    )
    ax.set_xlim(-0.22, 1.22)
    ax.add_patch(Circle((-0.17, H - 0.02), 0.018, fc="none", ec=NEUTRAL, lw=1.2, ls="--"))
    ax.text(
        -0.14,
        H - 0.02,
        "uncertain: certainty under 80 %",
        va="center",
        fontsize=8,
        color=theme.muted,
    )
    save(figure, "triangle", theme)


def bars(ax, counts: tuple[int, ...], theme: Theme) -> None:
    total = sum(counts)
    k = len(counts)
    tints = [REJECT, REJECT, NEUTRAL, theme.adopt, theme.adopt] if k == 5 else [NEUTRAL] * k
    for level, count in enumerate(counts):
        ax.bar(
            level,
            count / total,
            color=tints[level],
            alpha=0.35 + 0.65 * (abs(level - 2) / 2),
            width=0.78,
        )
    ax.set_ylim(0, 1)
    ax.set_xticks(range(k), SCORES, fontsize=7)
    ax.tick_params(length=0)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def gallery(theme: Theme) -> None:
    rule = VerdictRule()
    cases = [
        ("Everyone for", (0, 0, 0, 2, 18)),
        ("Leaning for", (1, 2, 4, 9, 4)),
        ("Everyone against", (16, 4, 0, 0, 0)),
        ("Two camps", (10, 0, 0, 0, 10)),
        ("Spread out", (4, 4, 4, 4, 4)),
        ("Everyone neutral", (0, 1, 18, 1, 0)),
    ]
    figure = plt.figure(figsize=(9.6, 3.6))
    figure.patch.set_alpha(0)
    mpl.rcParams.update(
        {"text.color": theme.ink, "xtick.color": theme.muted, "axes.edgecolor": theme.line}
    )
    grid = figure.add_gridspec(2, len(cases), height_ratios=(1, 1.35), hspace=0.08, wspace=0.25)
    for index, (title, counts) in enumerate(cases):
        top = figure.add_subplot(grid[0, index])
        bars(top, counts, theme)
        top.set_title(title, fontsize=9, color=theme.ink)
        bottom = figure.add_subplot(grid[1, index])
        weights = place(VoteCounts(counts))
        verdict = rule.classify(weights)
        frame(bottom, theme, rail=False)
        x, y = xy(*(float(w) for w in weights.as_tuple()))
        c = colour(verdict, theme)
        bottom.add_patch(Circle((x, y), 0.06, color=c))
        bottom.text(0.5, -0.1, verdict, ha="center", va="top", fontsize=9, color=c, weight="bold")
    save(figure, "gallery", theme)


def leik_gini(theme: Theme) -> None:
    figure, ax = setup(theme, 5.6, 3.4)
    shares = [i / 400 for i in range(401)]
    ax.plot(
        shares,
        [2 * min(a, 1 - a) for a in shares],
        color=theme.ink,
        lw=2,
        label=f"Leik  2·min(a, 1{MINUS}a)",
    )
    ax.plot(
        shares, [4 * a * (1 - a) for a in shares], color=GINI, lw=2, label=f"Gini  4·a·(1{MINUS}a)"
    )
    for value, c in ((0.2, theme.ink), (0.36, GINI)):
        ax.plot([0.1], [value], "o", color=c, ms=5)
        ax.annotate(
            f"{value:.0%}",
            (0.1, value),
            xytext=(10, -8),
            textcoords="offset points",
            color=c,
            fontsize=9,
        )
    ax.axvline(0.1, color=theme.muted, lw=0.7, ls=(0, (2, 3)))
    ax.text(0.105, 0.97, "10 % dissent", color=theme.muted, fontsize=8, va="top")
    ax.set_xlabel("share of the votes above one threshold, a")
    ax.set_ylabel("disagreement at that threshold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", fontsize=9, labelcolor=theme.ink)
    save(figure, "leik-gini", theme)


def random_counts(generator: random.Random, votes: int) -> tuple[int, ...]:
    gammas = [generator.gammavariate(1.0, 1.0) for _ in range(5)]
    total = sum(gammas)
    counts = [int(votes * g / total) for g in gammas]
    counts[0] += votes - sum(counts)
    return tuple(counts)


def straightening(theme: Theme) -> None:
    generator = random.Random(SEED)
    samples = [VoteCounts(random_counts(generator, 400)) for _ in range(3000)]
    figure, axes = setup(theme, 9.0, 3.9, columns=2)
    for ax, title, weigh in (
        (axes[0], "Leik weights: four notches never reached", leik_weights),
        (axes[1], "After straightening: the whole triangle", place),
    ):
        frame(ax, theme)
        points = [xy(*(float(w) for w in weigh(votes).as_tuple())) for votes in samples]
        ax.scatter(
            *zip(*points, strict=True), s=1.2, color=theme.muted, alpha=0.55, lw=0, rasterized=True
        )
        ax.set_title(title, fontsize=9.5, color=theme.ink)
    for k in range(4):
        x0, x1 = k / 4, (k + 1) / 4
        axes[0].add_patch(
            Polygon(
                [(x0, 0), (x1, 0), ((x0 + x1) / 2, H / 4)],
                fc=theme.debate,
                alpha=0.18,
                ec=theme.debate,
                lw=0.8,
            )
        )
    save(figure, "straightening", theme)


def certainty(theme: Theme) -> None:
    rule = VerdictRule()
    figure, axes = setup(theme, 9.0, 4.0, columns=2)
    base = (1, 1, 3, 6, 4)
    for ax, scale in ((axes[0], 1), (axes[1], 10)):
        counts = tuple(scale * n for n in base)
        result = VerdictTriangle(kept_samples=400).estimate(
            Histograms([VoteCounts(counts, name="item")]), seed=SEED
        )
        item = result.value.items[0]
        regions(ax, rule, theme, alpha=0.08)
        frame(ax, theme)
        ax.scatter(
            *zip(*(xy(*sample.as_tuple()) for sample in item.samples), strict=True),
            s=7,
            c=[colour(rule.classify(sample), theme) for sample in item.samples],
            alpha=0.5,
            lw=0,
            rasterized=True,
        )
        x, y = xy(*(float(w) for w in item.weights.as_tuple()))
        c = colour(item.call, theme)
        ax.add_patch(Circle((x, y), 0.026, fc=theme.ink, ec="none"))
        call = item.call if item.call != item.verdict else f"{item.call}"
        ax.set_title(
            f"{item.votes} votes: {item.verdict}, certainty {item.certainty:.0%} → {call}",
            fontsize=9.5,
            color=c,
        )
    save(figure, "certainty", theme)


def main() -> None:
    for theme in THEMES:
        hero(theme)
        gallery(theme)
        leik_gini(theme)
        straightening(theme)
        certainty(theme)


if __name__ == "__main__":
    main()
