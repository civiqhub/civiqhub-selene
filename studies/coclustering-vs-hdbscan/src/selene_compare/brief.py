# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""A bridging brief: what a co-clustering tells someone who has to write a bridging item.

The brief holds aggregates only: approval rates of groups over blocks and over items,
never the group or the vote of a voter. Its thresholds are conventions of this study, to
be tuned on real collectives; nothing here validates them.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from selene_compare.bridging import group_disagreement

__all__ = ["BlockReading", "Brief", "FaultLine", "bridging_brief", "format_brief"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class BlockReading:
    """How the groups answer one block of items.

    Attributes:
        block: The index of the block.
        n_items: The number of items whose main block it is.
        rates: The approval rate of each group over the block.
        kind: ``common ground`` when a majority of every group approves, ``no support``
            when no group does, ``fault line`` when the groups are far apart, ``lukewarm``
            otherwise.
    """

    block: int
    n_items: int
    rates: tuple[float, ...]
    kind: str


@dataclass(frozen=True)
class FaultLine:
    """Two groups that disagree, and where.

    Attributes:
        groups: The two groups.
        disagreement: The expected Hamming disagreement between a voter of each.
        split_blocks: The blocks where their approval rates are far apart.
        shared_blocks: The blocks both approve: the ground a bridging item can stand on.
    """

    groups: tuple[int, int]
    disagreement: float
    split_blocks: tuple[int, ...]
    shared_blocks: tuple[int, ...]


@dataclass(frozen=True)
class Brief:
    """The bridging brief of a collective.

    Attributes:
        shares: The share of the voters in each group.
        blocks: The reading of each block.
        fault_lines: The pairs of groups, from the most to the least opposed.
        near_bridges: For each fault-line block, its items from the most to the least
            approved by the group that approves them least: ``(item, smallest rate)``.
    """

    shares: tuple[float, ...]
    blocks: tuple[BlockReading, ...]
    fault_lines: tuple[FaultLine, ...]
    near_bridges: dict[int, tuple[tuple[int, float], ...]]


def _kind(rates: FloatArray, high: float, low: float, gap: float) -> str:
    if rates.min() >= high:
        return "common ground"
    if rates.max() <= low:
        return "no support"
    if rates.max() - rates.min() >= gap:
        return "fault line"
    return "lukewarm"


def bridging_brief(
    rates: FloatArray,
    shares: FloatArray,
    block_of_item: IntArray,
    *,
    high: float = 0.5,
    low: float = 0.25,
    gap: float = 0.3,
    top: int = 3,
) -> Brief:
    """Read a co-clustering as a bridging brief.

    Args:
        rates: Shape (Q, P): the approval rate of each item in each group.
        shares: Shape (Q,): the share of the voters in each group.
        block_of_item: Shape (P,): the main block of each item.
        high: A group approves a block from this rate.
        low: A group does not support a block up to this rate.
        gap: Two groups are apart on a block from this difference of rates.
        top: How many near-bridge items to keep per fault-line block.
    """
    rates = np.asarray(rates, dtype=np.float64)
    labels = np.asarray(block_of_item, dtype=np.int64)
    n_groups = rates.shape[0]
    n_blocks = int(labels.max()) + 1
    by_block = np.column_stack(
        [
            rates[:, labels == block].mean(axis=1)
            if np.any(labels == block)
            else np.full(n_groups, np.nan)
            for block in range(n_blocks)
        ]
    )
    blocks = tuple(
        BlockReading(
            block,
            int(np.sum(labels == block)),
            tuple(float(rate) for rate in by_block[:, block]),
            _kind(by_block[:, block], high, low, gap),
        )
        for block in range(n_blocks)
        if np.any(labels == block)
    )
    disagreement = group_disagreement(rates)
    lines = []
    for first in range(n_groups):
        for second in range(first + 1, n_groups):
            pair = by_block[[first, second]]
            split = tuple(
                reading.block
                for reading in blocks
                if abs(pair[0, reading.block] - pair[1, reading.block]) >= gap
            )
            shared = tuple(
                reading.block for reading in blocks if pair[:, reading.block].min() >= high
            )
            lines.append(
                FaultLine((first, second), float(disagreement[first, second]), split, shared)
            )
    lines.sort(key=lambda line: -line.disagreement)
    near: dict[int, tuple[tuple[int, float], ...]] = {}
    smallest = rates.min(axis=0)
    for reading in blocks:
        if reading.kind != "fault line":
            continue
        items = np.flatnonzero(labels == reading.block)
        ranked = items[np.argsort(-smallest[items], kind="stable")][:top]
        near[reading.block] = tuple((int(item), float(smallest[item])) for item in ranked)
    return Brief(tuple(float(share) for share in shares), blocks, tuple(lines), near)


def format_brief(brief: Brief, group_names: tuple[str, ...] | None = None) -> str:
    """The brief as plain text, one line per fact."""
    names = group_names or tuple(f"group {group}" for group in range(len(brief.shares)))
    sizes = ", ".join(f"{n} {s:.0%}" for n, s in zip(names, brief.shares, strict=True))
    lines = [f"Groups: {sizes}"]
    lines.append("Blocks (approval rate of each group):")
    for reading in brief.blocks:
        rates = ", ".join(f"{n} {r:.2f}" for n, r in zip(names, reading.rates, strict=True))
        head = f"  block {reading.block} ({reading.n_items} items)"
        lines.append(f"{head}: {rates} -> {reading.kind}")
    lines.append("Fault lines, most opposed first:")
    for line in brief.fault_lines:
        first, second = (names[group] for group in line.groups)
        lines.append(
            f"  {first} / {second}: disagreement {line.disagreement:.2f}; "
            f"split on blocks {list(line.split_blocks)}; "
            f"shared ground on blocks {list(line.shared_blocks)}"
        )
    lines.append("Near bridges (items of a fault-line block that its coldest group rejects least):")
    for block, items in brief.near_bridges.items():
        listed = ", ".join(f"item {item} ({rate:.2f})" for item, rate in items)
        lines.append(f"  block {block}: {listed}")
    return "\n".join(lines)
