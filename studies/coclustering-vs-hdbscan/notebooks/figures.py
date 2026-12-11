# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Small helpers shared by the notebooks of the study: tables and a few figures."""

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown
from matplotlib.axes import Axes
from numpy.typing import NDArray

from civiqhub_selene.viz import style

__all__ = [
    "contingency",
    "plot_contingency",
    "plot_histograms",
    "setup",
    "table",
]

IntArray = NDArray[np.int64]


def setup() -> None:
    """The look of the figures: light grid, no top and right spines."""
    plt.rcParams.update(
        {
            "figure.dpi": 90,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": style.GRID,
            "axes.axisbelow": True,
            "font.size": 9,
        }
    )


def table(header: Sequence[str], rows: Sequence[Sequence[Any]], digits: int = 2) -> Markdown:
    """A Markdown table; floats are rounded to ``digits`` and NaN reads as a dash."""

    def cell(value: Any) -> str:
        if isinstance(value, (float, np.floating)):
            return "-" if np.isnan(value) else f"{value:.{digits}f}"
        return str(value)

    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    return Markdown("\n".join(lines))


def contingency(
    rows: IntArray, columns: IntArray
) -> tuple[NDArray[np.int64], list[int], list[int]]:
    """Counts of items by two labellings, with the labels of the rows and of the columns."""
    row_labels = sorted(int(label) for label in np.unique(rows))
    column_labels = sorted(int(label) for label in np.unique(columns))
    counts = np.zeros((len(row_labels), len(column_labels)), dtype=np.int64)
    for i, row in enumerate(row_labels):
        for j, column in enumerate(column_labels):
            counts[i, j] = int(np.sum((rows == row) & (columns == column)))
    return counts, row_labels, column_labels


def plot_contingency(
    ax: Axes,
    rows: IntArray,
    columns: IntArray,
    *,
    title: str,
    row_names: Sequence[str] | None = None,
    xlabel: str = "cluster",
    ylabel: str = "block",
) -> None:
    """Draw the counts of items by two labellings; a column -1 is the noise of HDBSCAN."""
    counts, row_labels, column_labels = contingency(rows, columns)
    ax.imshow(counts, cmap="Blues", vmin=0, aspect="auto")
    for (i, j), count in np.ndenumerate(counts):
        if count:
            dark = count > counts.max() / 2
            ax.text(j, i, str(count), ha="center", va="center", color="white" if dark else "black")
    ax.set_xticks(range(len(column_labels)))
    ax.set_xticklabels(["noise" if label < 0 else str(label) for label in column_labels])
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(
        [row_names[label] if row_names is not None else str(label) for label in row_labels]
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(False)


def plot_histograms(ax: Axes, histograms: NDArray[np.float64], names: Sequence[str]) -> None:
    """Stacked bars: one histogram of votes per row, levels from the lowest to the highest."""
    colors = style.score_colors(histograms.shape[1])
    rows = np.arange(histograms.shape[0])
    left = np.zeros(histograms.shape[0])
    for level in range(histograms.shape[1]):
        ax.barh(rows, histograms[:, level], left=left, color=colors[level], edgecolor="white")
        left += histograms[:, level]
    ax.set_yticks(rows)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.grid(False)
