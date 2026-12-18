# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Draw the three figures of the home page: the Agora, co-clustering, the service.

The places and verdicts of the Agora are computed by :class:`~civiqhub_selene.ordinal.Agora`;
the groups and blocks of the co-clustering by
:class:`~civiqhub_selene.blocks.LatentBlockModel`, on votes drawn by
:func:`~civiqhub_selene.blocks.synthetic.make_votes` with a fixed seed. The third figure
is a diagram of the service and draws no data. Each figure is written twice, for the
light and the dark theme of the site, under ``docs/_static/home/``.

Run it from the root of the repository, with the ``viz`` extra installed::

    python docs/_figures/home.py

The figures are committed; run the script again when the engine or a figure changes.
"""

from pathlib import Path

import agora
import numpy as np
from agora import THEMES, Theme, setup
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from civiqhub_selene.blocks import LatentBlockModel, SpectralStart
from civiqhub_selene.blocks.synthetic import make_votes, single_memberships
from civiqhub_selene.ordinal import Agora, VerdictRule
from civiqhub_selene.viz.style import score_colors

OUT = Path(__file__).resolve().parents[1] / "_static" / "home"
SEED = 20261218
# The surface of a cell shown without a vote, in each theme.
ABSTENTION = {"light": "#e2e8f0", "dark": "#404040"}


def save(figure, name: str, theme: Theme) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        OUT / f"{name}-{theme.name}.svg",
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.04,
        dpi=200,
        metadata={"Date": None, "Creator": None},
    )
    agora.plt.close(figure)


def agora_tile(theme: Theme) -> None:
    """The twelve proposals of the Agora page, placed and called by the engine."""
    result = Agora().estimate(agora.synthetic_items(), seed=agora.SEED).value
    figure, ax = setup(theme, 3.6, 3.0)
    agora.regions(ax, VerdictRule(), theme, alpha=0.16)
    agora.frame(ax, theme, rail=False)
    agora.corners(ax, theme, r=0.06, labels=False)
    for item in result.items:
        x, y = agora.xy(*(float(w) for w in item.weights.as_tuple()))
        c = agora.colour(item.call, theme)
        hollow = item.call == "uncertain"
        ax.add_patch(
            Circle(
                (x, y), 0.03, fc="none" if hollow else c, ec=c, lw=1.6, ls="--" if hollow else "-"
            )
        )
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.08, agora.H + 0.14)
    save(figure, "agora", theme)


def matrix(ax, image: np.ndarray, theme: Theme) -> None:
    ax.imshow(image, aspect="auto", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(theme.line)
        side.set_linewidth(0.8)


def coclustering_tile(theme: Theme) -> None:
    """A vote matrix as it is collected, then sorted by the groups and blocks found."""
    votes, _ = make_votes(single_memberships((14, 12, 10)), single_memberships((8, 7)), seed=SEED)
    model = LatentBlockModel(n_groups=3, n_blocks=2, n_starts=1, initialization=SpectralStart())
    value = model.estimate(votes, seed=SEED).value
    palette = np.array([to_rgba(c) for c in score_colors(votes.n_levels)])
    blank = np.array(to_rgba(ABSTENTION[theme.name]))

    def image(rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        levels = votes.levels[np.ix_(rows, columns)]
        picture = np.tile(blank, (*levels.shape, 1))
        voted = levels > 0
        picture[voted] = palette[levels[voted] - 1]
        return picture

    generator = np.random.default_rng(SEED)
    n_voters, n_items = votes.shape
    raw = image(generator.permutation(n_voters), generator.permutation(n_items))
    rows, columns = value.display_order()
    figure, (before, after) = setup(theme, 3.6, 2.6, columns=2)
    figure.subplots_adjust(wspace=0.5)
    matrix(before, raw, theme)
    matrix(after, image(rows, columns), theme)
    groups = np.bincount(value.group_index, minlength=value.n_groups)
    blocks = np.bincount(value.block_index, minlength=value.n_blocks)
    for edge in np.cumsum(groups)[:-1]:
        after.axhline(edge - 0.5, color=theme.ink, lw=1.1)
    for edge in np.cumsum(blocks)[:-1]:
        after.axvline(edge - 0.5, color=theme.ink, lw=1.1)
    figure.add_artist(
        FancyArrowPatch(
            (0.475, 0.5),
            (0.555, 0.5),
            transform=figure.transFigure,
            arrowstyle="-|>",
            mutation_scale=12,
            color=theme.muted,
            lw=1.2,
        )
    )
    save(figure, "coclustering", theme)


def service_tile(theme: Theme) -> None:
    """Votes go to the service or the MCP server, which return a result with its provenance."""
    figure, ax = setup(theme, 3.0, 3.0)
    ax.set_xlim(0, 3.0)
    ax.set_ylim(0, 3.0)
    ax.axis("off")
    boxes = (
        (2.2, "votes", False),
        (1.2, "service or MCP server", True),
        (0.2, "result and provenance", False),
    )
    for y, label, main in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (0.3, y),
                2.4,
                0.6,
                boxstyle="round,pad=0,rounding_size=0.12",
                fc=theme.adopt if main else "none",
                ec=theme.adopt if main else theme.line,
                lw=1.3,
            )
        )
        ink = theme.ink
        if main:
            ink = "#FFFFFF" if theme.name == "light" else "#000000"
        ax.text(1.5, y + 0.3, label, ha="center", va="center", fontsize=11, color=ink)
    for top in (2.2, 1.2):
        ax.add_artist(
            FancyArrowPatch(
                (1.5, top - 0.02),
                (1.5, top - 0.38),
                arrowstyle="-|>",
                mutation_scale=12,
                color=theme.muted,
                lw=1.2,
            )
        )
    save(figure, "service", theme)


def main() -> None:
    for theme in THEMES:
        agora_tile(theme)
        coclustering_tile(theme)
        service_tile(theme)


if __name__ == "__main__":
    main()
