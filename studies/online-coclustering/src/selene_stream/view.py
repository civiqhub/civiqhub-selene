# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Draw the frames of :func:`selene_stream.live.replay`: live in a notebook, or animated.

:class:`LiveView` draws a frame in six panels: the members in the simplex of the groups,
the propositions in the simplex of the blocks, the opinions of the co-clusters, the stream
of events, the distance to the truth and the prequential regret. :func:`play` runs a replay
and redraws the view in a notebook after each batch; :func:`animate` turns recorded frames
into an animation that can be saved as a GIF or an HTML player.

Needs the ``viz`` extra of the engine (matplotlib); :func:`play` also needs IPython.
"""

import io
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from civiqhub_selene.blocks._arrays import FloatArray
from civiqhub_selene.viz import style
from selene_stream.events import Kind
from selene_stream.live import Frame, Stream, replay
from selene_stream.online import Settings

__all__ = ["LiveView", "animate", "play", "png"]

ROLLING_HOURS = 24.0
"""Window of the rolling prequential regret, in hours."""

_SQRT3_2 = float(np.sqrt(3.0) / 2.0)
_CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, _SQRT3_2], [0.0, 0.0]])
_BLOCK_MARKERS = ("o", "s", "^", "D", "v", "P")


def _ternary(weights: FloatArray) -> FloatArray:
    """Shape (n, 2): points of the 3-simplex in the plane, vertex 1 bottom left."""
    points = np.empty((weights.shape[0], 2))
    points[:, 0] = weights[:, 1] + 0.5 * weights[:, 2]
    points[:, 1] = _SQRT3_2 * weights[:, 2]
    return points


def _clock(hours: float) -> str:
    """``day 2, 14:30`` for 38.5 hours after the opening."""
    day = int(hours // 24) + 1
    minutes = round((hours % 24) * 60)
    if minutes == 24 * 60:
        day, minutes = day + 1, 0
    return f"day {day}, {minutes // 60:02d}:{minutes % 60:02d}"


def _simplex_axes(ax: Any, labels: Sequence[str]) -> None:
    ax.plot(_CORNERS[:, 0], _CORNERS[:, 1], color=style.INK_MUTED, lw=0.8, zorder=0)
    offsets = ((-0.03, -0.06, "right"), (1.03, -0.06, "left"), (0.5, _SQRT3_2 + 0.04, "center"))
    for (x, y, align), label in zip(offsets, labels, strict=True):
        ax.text(x, y, label, ha=align, va="center", fontsize=8, color=style.INK_SECONDARY)
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.12, _SQRT3_2 + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")


def _tracked_members(stream: Stream, start: float, count: int = 1) -> list[int]:
    """Members to follow: per true group, the pure member present at ``start`` who is
    shown the most propositions; then the most shown mixed member."""
    truth = stream.truth
    shown = np.bincount(truth.cell_member, minlength=truth.member_time.size)
    present = truth.member_time <= start
    main = truth.member_memberships.argmax(axis=1)
    pure = truth.member_memberships.max(axis=1) > 0.99
    chosen: list[int] = []
    for group in range(truth.member_memberships.shape[1]):
        pool = np.flatnonzero(present & pure & (main == group))
        if pool.size:
            chosen += pool[np.argsort(-shown[pool], kind="stable")[:count]].tolist()
    mixed = np.flatnonzero(present & (truth.member_memberships.max(axis=1) < 0.7))
    if mixed.size:
        chosen.append(int(mixed[np.argmax(shown[mixed])]))
    return chosen


class LiveView:
    """A figure of six panels that :meth:`draw` updates with each frame.

    Top: the members in the simplex of the groups (coloured by their true main group; the
    followed members leave a trail, their true place is a cross), the propositions in the
    simplex of the blocks (marked by their true main block), the estimated opinions of the
    co-clusters with the true ones in brackets. Bottom, over the hours of the stream: the
    events per hour, the distance to the truth, the prequential regret.

    The view keeps the history of the frames it drew; a frame earlier than the last one
    drawn starts a new history, so that an animation can loop.
    """

    def __init__(
        self,
        stream: Stream,
        *,
        title: str = "",
        start: float = 8.0,
        dpi: int = 90,
        tracked: Sequence[int] | None = None,
    ) -> None:
        self.stream = stream
        self.title = title
        truth = stream.truth
        self.n_groups = truth.member_memberships.shape[1]
        self.n_blocks = truth.item_memberships.shape[1]
        if self.n_groups != 3 or self.n_blocks != 3:
            raise ValueError("the view draws three groups and three blocks")
        self.tracked = list(tracked) if tracked is not None else _tracked_members(stream, start)
        self.history: list[Frame] = []
        self.trails: dict[int, list[FloatArray]] = {member: [] for member in self.tracked}
        self.figure = Figure(figsize=(12.0, 6.6), dpi=dpi, layout="constrained")
        self._build(start)
        self._laid_out = False

    # Setting up the artists, once.

    def _build(self, start: float) -> None:
        figure, truth = self.figure, self.stream.truth
        grid = figure.add_gridspec(2, 3, height_ratios=(1.35, 1.0))
        self.ax_members = figure.add_subplot(grid[0, 0])
        self.ax_items = figure.add_subplot(grid[0, 1])
        self.ax_tables = figure.add_subplot(grid[0, 2])
        self.ax_stream = figure.add_subplot(grid[1, 0])
        self.ax_error = figure.add_subplot(grid[1, 1])
        self.ax_regret = figure.add_subplot(grid[1, 2])
        self.header = figure.suptitle("", x=0.01, ha="left", fontsize=10, color=style.INK)

        groups = [f"group {q + 1}" for q in range(self.n_groups)]
        _simplex_axes(self.ax_members, groups)
        self.ax_members.set_title("Members: estimated memberships", fontsize=9)
        self.members_dots = self.ax_members.scatter([], [], s=9, alpha=0.55, linewidths=0, zorder=2)
        self.trail_lines: dict[int, Any] = {}
        self.trail_heads: dict[int, Any] = {}
        for member in self.tracked:
            true = truth.member_memberships[member]
            color = style.GROUP_COLORS[int(true.argmax())]
            target = _ternary(true[np.newaxis, :])[0]
            self.ax_members.plot(*target, marker="x", ms=7, mew=1.6, color=style.INK, zorder=4)
            (line,) = self.ax_members.plot([], [], color=color, lw=1.2, alpha=0.9, zorder=3)
            (head,) = self.ax_members.plot(
                [], [], marker="o", ms=7, mfc=color, mec=style.INK, mew=1.2, zorder=5, ls=""
            )
            self.trail_lines[member] = line
            self.trail_heads[member] = head
        self.ax_members.text(
            0.0,
            -0.02,
            "x: true place of a followed member",
            transform=self.ax_members.transAxes,
            fontsize=7,
            color=style.INK_MUTED,
        )

        _simplex_axes(self.ax_items, [f"block {b + 1}" for b in range(self.n_blocks)])
        self.ax_items.set_title("Propositions: estimated blocks", fontsize=9)
        self.items_dots = [
            self.ax_items.plot(
                [],
                [],
                ls="",
                marker=_BLOCK_MARKERS[b],
                ms=4.5,
                mfc="none",
                mec=style.BLOCK_COLOR,
                mew=0.9,
                alpha=0.8,
                label=f"block {b + 1}",
            )[0]
            for b in range(self.n_blocks)
        ]
        self.ax_items.legend(
            title="true block", loc="upper right", fontsize=7, title_fontsize=7, frameon=False
        )

        ramp = LinearSegmentedColormap.from_list("likert", style.SCORE_RAMP)
        self.table_image = self.ax_tables.imshow(
            np.full((self.n_groups, self.n_blocks), 3.0), cmap=ramp, vmin=1.0, vmax=5.0
        )
        self.table_texts = [
            [
                self.ax_tables.text(b, q, "", ha="center", va="center", fontsize=9, color=style.INK)
                for b in range(self.n_blocks)
            ]
            for q in range(self.n_groups)
        ]
        self.ax_tables.set_xticks(range(self.n_blocks), [f"block {b + 1}" for b in range(3)])
        self.ax_tables.set_yticks(range(self.n_groups), groups)
        self.ax_tables.tick_params(length=0, labelsize=8)
        for spine in self.ax_tables.spines.values():
            spine.set_visible(False)
        self.ax_tables.set_title(
            "Opinion of each co-cluster (1 to 5): estimate (truth)", fontsize=9
        )

        horizon = self.stream.horizon
        for ax in (self.ax_stream, self.ax_error, self.ax_regret):
            ax.set_xlim(start, horizon)
            ax.grid(True, color=style.GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=8, colors=style.INK_MUTED)
            ax.set_xlabel("hours since the opening", fontsize=8, color=style.INK_SECONDARY)
            ticks = np.arange(0.0, horizon + 1e-9, 24.0)
            ax.set_xticks(ticks[ticks >= start - 1e-9] if ticks.size > 1 else ticks)

        log = self.stream.log
        hours = np.arange(np.floor(start), np.ceil(horizon) + 1.0)
        top = max(
            np.histogram(log.time[log.kind == kind], bins=hours)[0].max(initial=1)
            for kind in (Kind.SHOW, Kind.VOTE)
        )
        self.ax_stream.set_ylim(0, 1.1 * top)
        (self.shows_line,) = self.ax_stream.plot(
            [], [], drawstyle="steps-pre", color=style.INK_MUTED, lw=0.8, label="shown"
        )
        (self.votes_line,) = self.ax_stream.plot(
            [], [], drawstyle="steps-pre", color=style.INK, lw=1.0, label="votes"
        )
        self.ax_stream.legend(loc="upper right", fontsize=7, frameon=False, ncols=2)
        self.ax_stream.set_title("The stream: events per batch", fontsize=9)

        self.error_lines = {
            "member_error": self.ax_error.plot([], [], color=style.INK, lw=1.2, label="members")[0],
            "item_error": self.ax_error.plot(
                [], [], color=style.INK_SECONDARY, lw=1.0, ls=(0, (4, 2)), label="propositions"
            )[0],
            "table_error": self.ax_error.plot(
                [], [], color=style.INK_MUTED, lw=1.0, ls=(0, (1, 1.5)), label="tables"
            )[0],
        }
        self.ax_error.set_ylim(0.0, 0.8)
        self.ax_error.legend(loc="upper right", fontsize=7, frameon=False)
        self.ax_error.set_title("Distance to the truth (total variation)", fontsize=9)

        self.ax_regret.axhline(0.0, color=style.INK_MUTED, lw=0.8)
        (self.regret_line,) = self.ax_regret.plot([], [], color=style.INK, lw=1.2)
        self.ax_regret.set_ylim(-0.1, 0.6)
        self.ax_regret.set_title(
            f"Prequential regret per vote, last {ROLLING_HOURS:.0f} h", fontsize=9
        )

    # Drawing a frame.

    def record(self, frame: Frame) -> None:
        """Add ``frame`` to the history and the trails without drawing it.

        A frame no later than the last one recorded starts a new history.
        """
        if self.history and frame.batch <= self.history[-1].batch:
            self.history = []
            self.trails = {member: [] for member in self.tracked}
        self.history.append(frame)
        points = _ternary(frame.theta[np.isin(frame.members, self.tracked)])
        members = frame.members[np.isin(frame.members, self.tracked)]
        for member, point in zip(members.tolist(), points, strict=True):
            self.trails[member].append(point)

    def draw(self, frame: Frame) -> Figure:
        """Record ``frame`` (unless it is the last one recorded) and update every panel with
        it; returns the figure."""
        if not self.history or self.history[-1] is not frame:
            self.record(frame)
        truth = self.stream.truth
        points = _ternary(frame.theta)
        self.members_dots.set_offsets(points)
        main = truth.member_memberships[frame.members].argmax(axis=1)
        colors = [style.GROUP_COLORS[group] for group in main.tolist()]
        self.members_dots.set_facecolor(colors)
        for member in self.tracked:
            trail = np.array(self.trails[member]).reshape(-1, 2)
            self.trail_lines[member].set_data(trail[:, 0], trail[:, 1])
            head = trail[-1:] if trail.size else np.empty((0, 2))
            self.trail_heads[member].set_data(head[:, 0], head[:, 1])

        item_points = _ternary(frame.phi)
        true_block = truth.item_memberships[frame.items].argmax(axis=1)
        for block, line in enumerate(self.items_dots):
            chosen = item_points[true_block == block]
            line.set_data(chosen[:, 0], chosen[:, 1])

        self.table_image.set_data(frame.latent_mean)
        for q in range(self.n_groups):
            for b in range(self.n_blocks):
                self.table_texts[q][b].set_text(
                    f"{frame.latent_mean[q, b]:.1f}\n({frame.true_latent_mean[q, b]:.1f})"
                )

        frames = self.history[1:] if len(self.history) > 1 else []
        hours = np.array([f.time for f in frames])
        self.shows_line.set_data(hours, [f.shows for f in frames])
        self.votes_line.set_data(hours, [f.votes for f in frames])
        every = np.array([f.time for f in self.history])
        for name, line in self.error_lines.items():
            line.set_data(every, [getattr(f, name) for f in self.history])
        if frames:
            regret = np.array([f.score_truth - f.score for f in frames])
            votes = np.array([f.votes for f in frames], dtype=np.float64)
            rolling = np.empty(hours.size)
            low = 0
            for k in range(hours.size):
                while hours[low] <= hours[k] - ROLLING_HOURS:
                    low += 1
                rolling[k] = regret[low : k + 1].sum() / max(votes[low : k + 1].sum(), 1.0)
            self.regret_line.set_data(hours, rolling)
            self.ax_regret.set_ylim(
                min(-0.1, float(np.min(rolling)) - 0.05), max(0.6, float(np.max(rolling)) + 0.05)
            )
        else:
            self.regret_line.set_data([], [])

        name = f"  ·  {self.title}" if self.title else ""
        switched = "  ·  names of the groups changed" if frame.switched else ""
        self.header.set_text(
            f"{_clock(frame.time)}  ·  batch {frame.batch}  ·  {frame.members.size} members  ·  "
            f"{frame.items.size} propositions  ·  {frame.votes_so_far:,} votes{name}{switched}"
        )
        if not self._laid_out:
            # Lay the panels out once, on the first frame: a constrained layout at every
            # drawing would cost more than the drawing itself.
            self.figure.draw_without_rendering()
            self.figure.set_layout_engine("none")
            self._laid_out = True
        return self.figure


# Playing and recording --------------------------------------------------------------------


def play(
    stream: Stream,
    settings: Settings | None = None,
    *,
    title: str = "",
    every: int = 1,
    pace: float = 0.0,
    view: LiveView | None = None,
    **replay_settings: Any,
) -> list[Frame]:
    """Replay ``stream`` and redraw the view in the notebook after each batch.

    Needs IPython (a notebook, or the ``notebooks`` group of the study).

    Args:
        stream: The events and their truth.
        settings: The estimator.
        title: Written in the header.
        every: Redraw every this many batches (the estimator still runs every batch).
        pace: Fewest seconds between two drawings, to slow the replay down.
        view: The view to draw in; a new one by default.
        replay_settings: Arguments of :func:`replay` (``start``, ``width``, ``begin``,
            ``seed``, ``until``).

    Returns:
        Every frame, to animate or study afterwards.
    """
    from IPython.display import Image, display

    start = float(replay_settings.get("start", 8.0))
    view = view if view is not None else LiveView(stream, title=title, start=start)
    frames: list[Frame] = []
    handle = None
    last = 0.0
    for frame in replay(stream, settings, **replay_settings):
        frames.append(frame)
        if frame.batch % every and frame.time < stream.horizon - 1e-9:
            view.record(frame)
            continue
        view.draw(frame)
        wait = pace - (time.perf_counter() - last)
        if wait > 0:
            time.sleep(wait)
        # A PNG of our own, so that the frame shows wherever IPython runs, whatever the
        # backend of matplotlib.
        picture = Image(data=png(view.figure), format="png")  # type: ignore[no-untyped-call]
        if handle is None:
            handle = display(picture, display_id=True)  # type: ignore[no-untyped-call]
        else:
            handle.update(picture)
        last = time.perf_counter()
    return frames


def png(figure: Figure) -> bytes:
    """The figure as PNG bytes."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return buffer.getvalue()


def animate(
    stream: Stream,
    frames: Sequence[Frame],
    *,
    title: str = "",
    every: int = 1,
    interval: float = 120.0,
    dpi: int = 80,
) -> FuncAnimation:
    """An animation of recorded frames, every ``every`` batches and always the last one.

    Save it with ``.save("live.gif", writer="pillow")``, or show it in a notebook with
    ``IPython.display.HTML(animation.to_jshtml())``.
    """
    if not frames:
        raise ValueError("no frame to animate")
    shown = [index for index, frame in enumerate(frames) if frame.batch % every == 0]
    if shown[-1] != len(frames) - 1:
        shown.append(len(frames) - 1)
    view = LiveView(stream, title=title, start=frames[0].time, dpi=dpi)

    def update(position: int) -> list[Any]:
        # Frames skipped by ``every`` still leave their trace in the history.
        first = shown[position - 1] + 1 if position else 0
        for frame in frames[first : shown[position]]:
            view.record(frame)
        view.draw(frames[shown[position]])
        return []

    return FuncAnimation(
        view.figure,
        update,
        frames=len(shown),
        interval=interval,
        blit=False,
        repeat=True,
        cache_frame_data=False,
    )
