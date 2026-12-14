# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The event log: what a worker would receive, in time order, and nothing of the truth.

An event says that a member joined, that a proposition opened or closed, that a proposition
was shown to a member, or that a member voted. The log is columnar: one array per field,
sorted by time. It is cut into batches by time windows, and any instant of it can be read
back as a vote matrix of the engine, for the references that need one.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Literal

import numpy as np

from civiqhub_selene.blocks import VoteMatrix
from civiqhub_selene.blocks._arrays import BoolArray, FloatArray, IntArray

__all__ = ["Batch", "EventLog", "Kind", "Perimeter", "Snapshot"]

Perimeter = Literal["listed", "complete"]


class Kind(IntEnum):
    """The kind of an event. At equal times, events apply in this order."""

    JOIN = 0
    OPEN = 1
    SHOW = 2
    VOTE = 3
    CLOSE = 4


@dataclass(frozen=True, eq=False)
class Batch:
    """The events of one window ``[start, end)``, as views on the log.

    Attributes:
        index: The number of the batch, from 1.
        start: Start of the window, in hours.
        end: End of the window, in hours.
        time, kind, member, item, level: The events of the window.
    """

    index: int
    start: float
    end: float
    time: FloatArray
    kind: IntArray
    member: IntArray
    item: IntArray
    level: IntArray

    def __len__(self) -> int:
        return int(self.time.shape[0])

    def of_kind(self, kind: Kind) -> np.ndarray:
        """The positions of the events of one kind."""
        return np.flatnonzero(self.kind == kind)

    @property
    def touched_members(self) -> IntArray:
        """The members whose cells this batch changes (shown or voted), sorted."""
        cells = (self.kind == Kind.SHOW) | (self.kind == Kind.VOTE)
        touched: IntArray = np.unique(self.member[cells])
        return touched


@dataclass(frozen=True, eq=False)
class Snapshot:
    """The cells of the members and propositions present at one instant.

    Attributes:
        time: The instant, in hours.
        members: The indices of the members present, in order of arrival.
        items: The indices of the propositions opened so far, in order of opening.
        levels: Shape (members, items): 0 for no vote, ``k`` for a vote at level ``k``.
        shown: Shape (members, items): the cell enters the likelihood.
    """

    time: float
    members: IntArray
    items: IntArray
    levels: IntArray
    shown: BoolArray

    def vote_matrix(self) -> VoteMatrix:
        """The snapshot as a vote matrix of the engine, members ``v<i>`` and items ``i<j>``."""
        return VoteMatrix.from_arrays(
            self.levels,
            shown=self.shown,
            voters=[f"v{i + 1}" for i in self.members],
            items=[f"i{j + 1}" for j in self.items],
        )


@dataclass(frozen=True, eq=False)
class EventLog:
    """Events sorted by time, then by kind.

    Members and propositions are numbered from 0 in order of arrival. A field that does not
    apply to an event holds -1 (the item of a JOIN, the member of an OPEN, the level of
    anything but a VOTE).

    Attributes:
        time: Shape (N,), hours, non-decreasing.
        kind: Shape (N,), a :class:`Kind`.
        member: Shape (N,).
        item: Shape (N,).
        level: Shape (N,): from 1 to ``n_levels`` for a vote.
        n_members: Members that ever join.
        n_items: Propositions that ever open.
        n_levels: Levels of the scale.
        horizon: End of the simulated time, in hours.
    """

    time: FloatArray
    kind: IntArray
    member: IntArray
    item: IntArray
    level: IntArray
    n_members: int
    n_items: int
    n_levels: int
    horizon: float

    def __post_init__(self) -> None:
        length = self.time.shape[0]
        for name in ("kind", "member", "item", "level"):
            if getattr(self, name).shape != (length,):
                raise ValueError(f"{name} has one entry per event")
        if length and (np.diff(self.time) < 0).any():
            raise ValueError("events are sorted by time")
        for array in (self.time, self.kind, self.member, self.item, self.level):
            array.setflags(write=False)

    def __len__(self) -> int:
        return int(self.time.shape[0])

    def count(self, kind: Kind) -> int:
        """The number of events of one kind."""
        return int(np.count_nonzero(self.kind == kind))

    # Batches -----------------------------------------------------------------------------

    def batches(self, width: float, *, start: float = 0.0) -> Iterator[Batch]:
        """Cut the log into windows ``(start + (b - 1) width, start + b width]``, b = 1, 2...

        Events at or before ``start`` are left out: they belong to the state a run starts
        from, which is ``snapshot(start)``; after the batch ``b``, the state has seen exactly
        the events of ``snapshot(start + b * width)``.
        The last window ends at or after the horizon. Empty windows are yielded too, so that
        the index of a batch is a clock.
        """
        if width <= 0:
            raise ValueError("the width of a window is positive")
        n_windows = max(1, int(np.ceil((self.horizon - start) / width)))
        edges = start + width * np.arange(n_windows + 1)
        edges[-1] = max(edges[-1], self.horizon) + 1e-9
        cuts = np.searchsorted(self.time, edges, "right")
        for index in range(n_windows):
            low, high = cuts[index], cuts[index + 1]
            yield Batch(
                index + 1,
                float(edges[index]),
                float(edges[index + 1]),
                self.time[low:high],
                self.kind[low:high],
                self.member[low:high],
                self.item[low:high],
                self.level[low:high],
            )

    # Snapshots ---------------------------------------------------------------------------

    def snapshot(self, time: float, perimeter: Perimeter = "listed") -> Snapshot:
        """The cells at ``time``, events at ``time`` included.

        ``listed``: a cell enters the likelihood once it is shown. ``complete``: every cell
        of a present member and an opened proposition enters, and a cell never shown reads
        as shown without a vote, which is the model of the companion notes as written.
        """
        upto = int(np.searchsorted(self.time, time, "right"))
        kind, member, item, level = (
            self.kind[:upto],
            self.member[:upto],
            self.item[:upto],
            self.level[:upto],
        )
        members = np.unique(member[kind == Kind.JOIN])
        items = np.unique(item[kind == Kind.OPEN])
        row = np.full(self.n_members, -1, dtype=np.int64)
        row[members] = np.arange(members.size)
        column = np.full(self.n_items, -1, dtype=np.int64)
        column[items] = np.arange(items.size)
        levels = np.zeros((members.size, items.size), dtype=np.int64)
        shown = np.zeros((members.size, items.size), dtype=np.bool_)
        on_show = kind == Kind.SHOW
        shown[row[member[on_show]], column[item[on_show]]] = True
        on_vote = kind == Kind.VOTE
        levels[row[member[on_vote]], column[item[on_vote]]] = level[on_vote]
        if perimeter == "complete":
            shown[:] = True
        elif perimeter != "listed":
            raise ValueError(f"the perimeter is 'listed' or 'complete', got {perimeter!r}")
        return Snapshot(float(time), members, items, levels, shown)

    # Files -------------------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write the log to a compressed ``.npz`` file."""
        np.savez_compressed(
            path,
            time=self.time,
            kind=self.kind,
            member=self.member,
            item=self.item,
            level=self.level,
            sizes=np.array([self.n_members, self.n_items, self.n_levels]),
            horizon=np.array(self.horizon),
        )

    @classmethod
    def load(cls, path: str | Path) -> "EventLog":
        """Read a log written by :meth:`save`."""
        with np.load(path) as data:
            n_members, n_items, n_levels = (int(value) for value in data["sizes"])
            return cls(
                data["time"].copy(),
                data["kind"].astype(np.int64),
                data["member"].astype(np.int64),
                data["item"].astype(np.int64),
                data["level"].astype(np.int64),
                n_members,
                n_items,
                n_levels,
                float(data["horizon"]),
            )
