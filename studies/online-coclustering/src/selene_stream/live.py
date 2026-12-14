# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Replay a stream of timestamped events through the online estimator, batch by batch.

A :class:`Stream` is an event log and its truth, drawn once and saved to a file: loading it
replays exactly the same events, at the same timestamps. :func:`replay` feeds them to an
online estimator, one batch of ``width`` hours after the other, and yields after each batch
a :class:`Frame`: what the estimator believes (the memberships of the members and of the
propositions, the tables of the co-clusters) and how far it is from the truth. The
estimator is seeded, so two replays of the same stream with the same settings yield the
same frames, bit for bit (only the wall-clock time of a batch differs).

:mod:`selene_stream.view` draws the frames, live in a notebook or into an animation.

The truth is read only to name the estimated groups and blocks after the true ones and to
measure errors: the estimator never reads it.
"""

import json
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
from typing import Any, Literal

import numpy as np

from civiqhub_selene.blocks._arrays import FloatArray, IntArray
from selene_stream.align import Matching
from selene_stream.events import EventLog, Kind
from selene_stream.observe import _truth_scores, level_scores
from selene_stream.online import OnlineMixedMembership, Settings
from selene_stream.references import cold_fit
from selene_stream.scenarios import SCENARIOS
from selene_stream.simulate import Truth, simulate
from selene_stream.world import Rate, Tables, TableSchedule

__all__ = [
    "ESTIMATORS",
    "Estimator",
    "Frame",
    "Stream",
    "clear_tables",
    "draw_stream",
    "estimator",
    "replay",
]

Estimator = Literal["exact", "stored", "recomputed"]

ESTIMATORS: dict[str, str] = {
    "exact": "exact incremental EM",
    "stored": "Algorithm 3, stored contributions",
    "recomputed": "Algorithm 3, recomputed contributions",
}
"""The estimators a replay can run, by short name."""

SWITCH_MARGIN = 0.02
"""A new matching of the labels replaces the previous one only if it is closer to the truth
by this much: below it, a change of names would only be noise on the screen."""


def estimator(name: Estimator, n_groups: int = 3, n_blocks: int = 3) -> Settings:
    """The settings of an estimator of :data:`ESTIMATORS`, with the exact M step."""
    if name == "exact":
        return Settings(n_groups=n_groups, n_blocks=n_blocks, estep="exact", response="exact")
    if name == "stored":
        return Settings(n_groups=n_groups, n_blocks=n_blocks, response="exact")
    if name == "recomputed":
        return Settings(
            n_groups=n_groups, n_blocks=n_blocks, contributions="recomputed", response="exact"
        )
    raise ValueError(f"unknown estimator {name!r}: one of {sorted(ESTIMATORS)}")


# The stream -------------------------------------------------------------------------------

_TRUTH_ARRAYS = (
    "member_time",
    "member_memberships",
    "roles",
    "switch_time",
    "switch_group",
    "drift_source",
    "drift_target",
    "activity",
    "item_time",
    "item_close",
    "item_memberships",
    "cell_member",
    "cell_item",
    "cell_time",
    "cell_block",
)


@dataclass(frozen=True, eq=False)
class Stream:
    """A stream of timestamped events and the truth it was drawn from.

    Attributes:
        log: The events, in time order.
        truth: What the simulator planted.
        recipe: How the stream was drawn (:func:`draw_stream`), to draw it again.
    """

    log: EventLog
    truth: Truth
    recipe: dict[str, Any] = field(default_factory=dict)

    @property
    def horizon(self) -> float:
        """End of the stream, in hours."""
        return self.log.horizon

    def save(self, path: str | Path) -> None:
        """Write the events, the truth and the recipe to one compressed ``.npz`` file."""
        log, truth = self.log, self.truth
        schedule = truth.tables
        arrays: dict[str, Any] = {
            "time": log.time,
            "kind": log.kind,
            "member": log.member,
            "item": log.item,
            "level": log.level,
            "sizes": np.array([log.n_members, log.n_items, log.n_levels]),
            "horizon": np.array(log.horizon),
            "table_times": np.array(schedule.times),
            "table_vote_rate": np.stack([tables.vote_rate for tables in schedule.tables]),
            "table_latent_mean": np.stack([tables.latent_mean for tables in schedule.tables]),
            "table_latent_spread": np.stack([tables.latent_spread for tables in schedule.tables]),
            "recipe": np.array(json.dumps(self.recipe, sort_keys=True)),
        }
        for name in _TRUTH_ARRAYS:
            arrays[f"truth_{name}"] = getattr(truth, name)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Stream":
        """Read a stream written by :meth:`save`."""
        with np.load(path) as data:
            n_members, n_items, n_levels = (int(value) for value in data["sizes"])
            log = EventLog(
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
            schedule = TableSchedule(
                tuple(float(value) for value in data["table_times"]),
                tuple(
                    Tables(rate, mean, spread)
                    for rate, mean, spread in zip(
                        data["table_vote_rate"],
                        data["table_latent_mean"],
                        data["table_latent_spread"],
                        strict=True,
                    )
                ),
            )
            truth = Truth(
                tables=schedule, **{name: data[f"truth_{name}"].copy() for name in _TRUTH_ARRAYS}
            )
            recipe = json.loads(str(data["recipe"]))
        return cls(log, truth, recipe)


def clear_tables(*, separation: float = 1.6, spread: float = 0.7) -> Tables:
    """Tables in which any two groups disagree on two blocks of three.

    Group ``q`` approves block ``q`` (latent mean ``3 + separation``) and rejects the two
    others (``3 - separation``). The vote rates are those of the bench (scenario S0), whose
    tables differ: there, groups 2 and 3 vote alike on blocks 1 and 3, and only block 2
    tells them apart.
    """
    bench = Tables.separated(3, 3, seed=1)
    signs = 2.0 * np.eye(3) - 1.0
    return Tables(bench.vote_rate, 3.0 + separation * signs, np.full((3, 3), spread))


def draw_stream(
    scenario: str = "S0",
    *,
    tables: Literal["clear", "bench"] = "clear",
    horizon: float = 168.0,
    seed: int = 2,
    initial_members: int = 40,
    member_rate: float = 1.0,
    initial_items: int = 60,
    item_rate: float = 0.2,
    activity_mean: float = 0.3,
    **scenario_settings: float,
) -> Stream:
    """Draw a stream from a scenario of :data:`selene_stream.scenarios.SCENARIOS`.

    The defaults make a small and dense Project, so that the simplex orders itself on the
    screen within a week: 40 members at the start and one more per hour, 60 propositions
    and one more every five hours, members three times as active as in the bench.

    Args:
        scenario: ``"S0"`` to ``"S4"`` with either tables, ``"S5"`` and ``"S6"`` with the
            bench's only.
        tables: ``"clear"`` (:func:`clear_tables`) or ``"bench"`` (those of the scenario).
        horizon: Hours drawn.
        seed: Seed of the simulation.
        initial_members, member_rate, initial_items, item_rate, activity_mean: Fields of
            :class:`selene_stream.world.World`; the rates are per hour and constant.
        scenario_settings: Arguments of the scenario, such as ``at`` for S2.
    """
    overrides: dict[str, Any] = {}
    if tables == "clear":
        if scenario in ("S5", "S6"):
            raise ValueError(f"{scenario} changes the shape of the tables: use tables='bench'")
        overrides["tables"] = TableSchedule.constant(clear_tables())
    elif tables != "bench":
        raise ValueError(f"tables is 'clear' or 'bench', got {tables!r}")
    world = SCENARIOS[scenario](
        **overrides,
        initial_members=initial_members,
        member_rate=Rate.constant(member_rate),
        initial_items=initial_items,
        item_rate=Rate.constant(item_rate),
        activity_mean=activity_mean,
        **scenario_settings,
    )
    log, truth = simulate(world, horizon, seed=seed)
    recipe = {
        "scenario": scenario,
        "tables": tables,
        "horizon": horizon,
        "seed": seed,
        "initial_members": initial_members,
        "member_rate": member_rate,
        "initial_items": initial_items,
        "item_rate": item_rate,
        "activity_mean": activity_mean,
        **scenario_settings,
    }
    return Stream(log, truth, recipe)


# The replay -------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Frame:
    """What the estimator believes after one batch, named after the truth.

    The columns of ``theta`` and the rows of the tables are in the order of the true
    groups, the columns of ``phi`` and of the tables in the order of the true blocks.

    Attributes:
        batch: Batches applied (0: the state the replay starts from).
        time: End of the batch, in hours.
        members: Shape (M,): the members present.
        theta: Shape (M, Q): their estimated memberships.
        items: Shape (P,): the propositions opened.
        phi: Shape (P, L): their estimated memberships.
        latent_mean: Shape (Q, L): estimated latent means (the opinion of each co-cluster).
        vote_rate: Shape (Q, L): estimated vote rates.
        true_latent_mean: Shape (Q, L): the true latent means at ``time``.
        matching: The names given to the estimated groups and blocks.
        switched: Whether the names changed at this batch.
        joins, opens, shows, votes: Events of the batch, by kind.
        cells: Shown cells so far.
        votes_so_far: Votes so far.
        member_error: Mean total variation between the estimated and the true memberships
            of the members with at least one shown cell.
        item_error: The same for the propositions.
        table_error: Mean total variation between the estimated and the true laws of the
            states of a cell, over the co-clusters.
        score: Log-score of the votes of the batch, each read before the batch.
        score_truth: The same under the truth.
        seconds: Wall-clock time of the batch: the only field that differs between replays.
    """

    batch: int
    time: float
    members: IntArray
    theta: FloatArray
    items: IntArray
    phi: FloatArray
    latent_mean: FloatArray
    vote_rate: FloatArray
    true_latent_mean: FloatArray
    matching: Matching
    switched: bool
    joins: int
    opens: int
    shows: int
    votes: int
    cells: int
    votes_so_far: int
    member_error: float
    item_error: float
    table_error: float
    score: float
    score_truth: float
    seconds: float

    def same_as(self, other: "Frame") -> bool:
        """Whether two frames agree on everything but :attr:`seconds`."""
        arrays = ("members", "theta", "items", "phi", "latent_mean", "vote_rate")
        numbers = (
            "batch",
            "time",
            "switched",
            "joins",
            "opens",
            "shows",
            "votes",
            "cells",
            "votes_so_far",
            "member_error",
            "item_error",
            "table_error",
            "score",
            "score_truth",
        )
        return (
            all(np.array_equal(getattr(self, name), getattr(other, name)) for name in arrays)
            and all(
                np.array_equal(getattr(self, name), getattr(other, name), equal_nan=True)
                for name in numbers
            )
            and self.matching.groups == other.matching.groups
            and self.matching.blocks == other.matching.blocks
        )


def _total_variation(a: FloatArray, b: FloatArray) -> FloatArray:
    distance: FloatArray = 0.5 * np.abs(a - b).sum(axis=-1)
    return distance


def _distance(
    laws: FloatArray,
    true_laws: FloatArray,
    phi: FloatArray,
    true_phi: FloatArray,
    groups: Sequence[int],
    blocks: Sequence[int],
) -> float:
    """The distance of :func:`selene_stream.align.match`, for one pair of permutations."""
    rows, columns = np.asarray(groups), np.asarray(blocks)
    table_term = float(_total_variation(laws[rows][:, columns], true_laws).mean())
    item_term = float(_total_variation(phi[:, columns], true_phi).mean()) if phi.size else 0.0
    return table_term + item_term


def _sticky_match(
    laws: FloatArray,
    true_laws: FloatArray,
    phi: FloatArray,
    true_phi: FloatArray,
    previous: Matching | None,
) -> Matching:
    """The best matching, unless the previous one is within :data:`SWITCH_MARGIN` of it."""
    n_groups, n_blocks = true_laws.shape[:2]
    best: Matching | None = None
    for groups in permutations(range(n_groups)):
        for blocks in permutations(range(n_blocks)):
            distance = _distance(laws, true_laws, phi, true_phi, groups, blocks)
            if best is None or distance < best.distance:
                best = Matching(groups, blocks, distance)
    assert best is not None
    if previous is None:
        return best
    kept = _distance(laws, true_laws, phi, true_phi, previous.groups, previous.blocks)
    if kept <= best.distance + SWITCH_MARGIN:
        return Matching(previous.groups, previous.blocks, kept)
    return best


def _frame(
    state: OnlineMixedMembership,
    truth: Truth,
    time_: float,
    *,
    batch: int,
    previous: Matching | None,
    counts: tuple[int, int, int, int],
    votes_so_far: int,
    scores: tuple[float, float],
    seconds: float,
) -> Frame:
    assert state.response is not None
    members, items = state.present_members, state.opened_items
    true_tables = truth.tables.at(time_)
    laws, true_laws = state.law, true_tables.state_probabilities()
    phi, true_phi = state.phi.data[items], truth.item_memberships[items]
    matching = _sticky_match(laws, true_laws, phi, true_phi, previous)
    groups, blocks = np.asarray(matching.groups), np.asarray(matching.blocks)
    theta = state.theta.data[members][:, groups]
    with_cells = np.array([len(state.member_cells[row]) > 0 for row in members.tolist()])
    true_theta = truth.memberships_at(time_)[members]
    member_error = (
        float(_total_variation(theta[with_cells], true_theta[with_cells]).mean())
        if with_cells.any()
        else float("nan")
    )
    aligned_phi = phi[:, blocks]
    item_error = (
        float(_total_variation(aligned_phi, true_phi).mean()) if items.size else float("nan")
    )
    table_error = float(_total_variation(laws[groups][:, blocks], true_laws).mean())
    response = state.response
    return Frame(
        batch=batch,
        time=float(time_),
        members=members.copy(),
        theta=theta.copy(),
        items=items.copy(),
        phi=aligned_phi.copy(),
        latent_mean=np.asarray(response.latent_mean, dtype=np.float64)[groups][:, blocks],
        vote_rate=np.asarray(response.vote_rate, dtype=np.float64)[groups][:, blocks],
        true_latent_mean=true_tables.latent_mean.copy(),
        matching=matching,
        switched=previous is not None
        and (previous.groups != matching.groups or previous.blocks != matching.blocks),
        joins=counts[0],
        opens=counts[1],
        shows=counts[2],
        votes=counts[3],
        cells=int(state.n_cells),
        votes_so_far=votes_so_far,
        member_error=member_error,
        item_error=item_error,
        table_error=table_error,
        score=scores[0],
        score_truth=scores[1],
        seconds=seconds,
    )


def replay(
    stream: Stream,
    settings: Settings | None = None,
    *,
    start: float = 8.0,
    width: float = 1.0,
    begin: Literal["cold", "uniform"] = "cold",
    seed: int = 0,
    until: float | None = None,
) -> Iterator[Frame]:
    """Feed the events of ``stream`` to an online estimator and yield a frame per batch.

    The first frame is the state the estimator starts from: the events up to ``start``,
    fitted cold by the engine (``begin="cold"``) or from memberships near uniform
    (``"uniform"``), then settled. Every later frame follows one batch of ``width`` hours.

    Args:
        stream: The events and their truth.
        settings: The estimator; :func:`estimator` ``("exact")`` by default.
        start: The instant the estimator starts from.
        width: Hours per batch.
        begin: How the first state is fitted.
        seed: Seed of the estimator (its Gibbs sweeps, its uniform start, the cold fit).
        until: Stop after the batch that reaches this instant; the end of the stream by
            default.
    """
    settings = settings if settings is not None else estimator("exact")
    log, truth = stream.log, stream.truth
    state = OnlineMixedMembership(settings, seed=seed)
    snapshot = log.snapshot(start)
    if begin == "cold":
        fit = cold_fit(
            snapshot,
            settings.n_groups,
            settings.n_blocks,
            seed=seed,
            voter_concentration=settings.voter_concentration,
            item_concentration=settings.item_concentration,
        )
        state.start(snapshot, fit.start())
    elif begin == "uniform":
        state.start(snapshot, OnlineMixedMembership.uniform_start(snapshot, settings, seed=seed))
    else:
        raise ValueError(f"begin is 'cold' or 'uniform', got {begin!r}")
    state.settle()
    upto = int(np.searchsorted(log.time, start, "right"))
    votes_so_far = int(np.count_nonzero(log.kind[:upto] == Kind.VOTE))
    frame = _frame(
        state,
        truth,
        start,
        batch=0,
        previous=None,
        counts=(0, 0, 0, 0),
        votes_so_far=votes_so_far,
        scores=(0.0, 0.0),
        seconds=0.0,
    )
    yield frame
    end = stream.horizon if until is None else min(until, stream.horizon)
    for batch in log.batches(width, start=start):
        if batch.start >= end - 1e-9:
            break
        votes = batch.of_kind(Kind.VOTE)
        members, items, levels = batch.member[votes], batch.item[votes], batch.level[votes]
        score = float(level_scores(state, members, items, levels).sum())
        score_truth = float(_truth_scores(truth, batch.end, members, items, levels).sum())
        tic = time.perf_counter()
        state.apply(batch)
        seconds = time.perf_counter() - tic
        votes_so_far += int(votes.size)
        frame = _frame(
            state,
            truth,
            min(batch.end, stream.horizon),
            batch=batch.index,
            previous=frame.matching,
            counts=(
                int(batch.of_kind(Kind.JOIN).size),
                int(batch.of_kind(Kind.OPEN).size),
                int(batch.of_kind(Kind.SHOW).size),
                int(votes.size),
            ),
            votes_so_far=votes_so_far,
            scores=(score, score_truth),
            seconds=seconds,
        )
        yield frame
