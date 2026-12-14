# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The simulator draws the model it claims, in time order, reproducibly."""

from pathlib import Path

import numpy as np
import pytest

from selene_stream.events import EventLog, Kind
from selene_stream.scenarios import SCENARIOS, base, drift, new_theme, split
from selene_stream.simulate import simulate
from selene_stream.world import MembershipLaw, Rate, Tables, TableSchedule, World


def _small(**settings: object) -> World:
    return base(initial_members=60, initial_items=8, **settings)  # type: ignore[arg-type]


def test_same_seed_same_log() -> None:
    first, _ = simulate(_small(), 48.0, seed=4)
    second, _ = simulate(_small(), 48.0, seed=4)
    other, _ = simulate(_small(), 48.0, seed=5)
    for name in ("time", "kind", "member", "item", "level"):
        assert np.array_equal(getattr(first, name), getattr(second, name))
    assert len(first) != len(other) or not np.array_equal(first.time, other.time)


def test_events_respect_time_and_causality() -> None:
    log, truth = simulate(_small(item_lifetime=30.0), 96.0, seed=1)
    order = np.lexsort((log.kind, log.time))
    assert np.array_equal(order, np.arange(len(log)))
    shows = log.kind == Kind.SHOW
    votes = log.kind == Kind.VOTE
    show_keys = log.member[shows] * log.n_items + log.item[shows]
    assert np.unique(show_keys).size == show_keys.size
    vote_keys = log.member[votes] * log.n_items + log.item[votes]
    assert np.isin(vote_keys, show_keys).all()
    show_time = dict(zip(show_keys.tolist(), log.time[shows].tolist(), strict=True))
    assert all(t >= show_time[k] for k, t in zip(vote_keys.tolist(), log.time[votes], strict=True))
    assert (log.time[shows] >= truth.member_time[log.member[shows]]).all()
    assert (log.time[shows] >= truth.item_time[log.item[shows]]).all()
    assert (log.time[shows | votes] < truth.item_close[log.item[shows | votes]]).all()
    assert ((log.level[votes] >= 1) & (log.level[votes] <= 5)).all()
    assert (log.level[~votes] == -1).all()


def test_stationary_votes_follow_the_tables() -> None:
    tables = Tables.separated(2, 2, seed=3)
    world = World(
        tables=TableSchedule.constant(tables),
        member_laws=((0.0, MembershipLaw.uniform(2, pure=1.0)),),
        item_laws=((0.0, MembershipLaw.uniform(2, pure=1.0)),),
        initial_members=1500,
        initial_items=60,
        member_rate=Rate.constant(0.0),
        item_rate=Rate.constant(0.0),
        activity_mean=0.2,
        activity_shape=2.0,
        vote_delay=0.0,
    )
    log, truth = simulate(world, 100.0, seed=7)
    shows = log.kind == Kind.SHOW
    votes = log.kind == Kind.VOTE
    group = truth.roles[truth.cell_member, truth.cell_block]
    keys = truth.cell_member * log.n_items + truth.cell_item
    vote_keys = log.member[votes] * log.n_items + log.item[votes]
    order = np.argsort(keys)
    position = order[np.searchsorted(keys[order], vote_keys)]
    voted = np.zeros(keys.size, dtype=bool)
    voted[position] = True
    level = np.zeros(keys.size, dtype=np.int64)
    level[position] = log.level[votes]
    law = tables.state_probabilities()
    assert shows.sum() == keys.size
    for q in range(2):
        for block in range(2):
            cells = (group == q) & (truth.cell_block == block)
            assert cells.sum() > 2000
            rate = voted[cells].mean()
            assert rate == pytest.approx(tables.vote_rate[q, block], abs=0.03)
            observed = np.bincount(level[cells & voted], minlength=6)[1:] / (cells & voted).sum()
            expected = law[q, block, 1:] / law[q, block, 1:].sum()
            assert np.abs(observed - expected).max() < 0.03


def test_snapshot_and_batches_agree_with_the_log() -> None:
    log, _ = simulate(_small(), 72.0, seed=2)
    snapshot = log.snapshot(36.0)
    upto = log.time <= 36.0
    assert snapshot.shown.sum() == np.count_nonzero(upto & (log.kind == Kind.SHOW))
    assert (snapshot.levels > 0).sum() == np.count_nonzero(upto & (log.kind == Kind.VOTE))
    assert (snapshot.levels[~snapshot.shown] == 0).all()
    complete = log.snapshot(36.0, "complete")
    assert complete.shown.all()
    matrix = snapshot.vote_matrix()
    assert matrix.shape == snapshot.levels.shape
    batches = list(log.batches(5.0))
    assert [batch.index for batch in batches] == list(range(1, len(batches) + 1))
    # The events at the start belong to the snapshot a run starts from, not to a batch.
    assert sum(len(batch) for batch in batches) == np.count_nonzero(log.time > 0.0)
    later = list(log.batches(5.0, start=20.0))
    assert sum(len(batch) for batch in later) == np.count_nonzero(log.time > 20.0)
    # After the batch b, the state has seen the events of snapshot(start + b * width).
    after = log.snapshot(20.0 + 3 * 5.0)
    seen = log.snapshot(20.0).shown.sum() + sum(
        batch.of_kind(Kind.SHOW).size for batch in later[:3]
    )
    assert after.shown.sum() == seen


def test_save_and_load(tmp_path: Path) -> None:
    log, _ = simulate(_small(), 24.0, seed=3)
    path = tmp_path / "log.npz"
    log.save(path)
    again = EventLog.load(path)
    assert again.n_members == log.n_members
    assert again.horizon == log.horizon
    for name in ("time", "kind", "member", "item", "level"):
        assert np.array_equal(getattr(again, name), getattr(log, name))


def test_membership_law() -> None:
    rng = np.random.default_rng(0)
    law = MembershipLaw((1.0, 2.0, 1.0), pure=0.6)
    drawn = law.draw(4000, rng)
    assert np.allclose(drawn.sum(axis=1), 1.0)
    assert (drawn.max(axis=1) == 1.0).mean() == pytest.approx(0.6, abs=0.03)
    assert drawn.argmax(axis=1).tolist().count(1) / 4000 == pytest.approx(0.5, abs=0.03)
    assert (drawn.max(axis=1) >= 0.5).all()


def test_rate_draws_a_poisson_process() -> None:
    rng = np.random.default_rng(1)
    rate = Rate((0.0, 10.0), (1.0, 5.0))
    counts = [rate.draw(20.0, rng) for _ in range(400)]
    assert np.mean([c.size for c in counts]) == pytest.approx(60.0, rel=0.05)
    assert all(np.all(np.diff(c) >= 0) for c in counts)


@pytest.mark.parametrize("code", sorted(SCENARIOS))
def test_every_scenario_runs(code: str) -> None:
    world = SCENARIOS[code](initial_members=40, initial_items=6, member_rate=Rate.constant(0.5))
    log, truth = simulate(world, 200.0, seed=1)
    assert log.count(Kind.VOTE) > 0
    assert truth.shape == world.shape


def test_drift_moves_roles_and_memberships() -> None:
    world = drift(initial_members=300, share=1.0, start=10.0, end=20.0)
    _, truth = simulate(world, 30.0, seed=0)
    moving = np.flatnonzero(truth.drift_source == 0)
    assert moving.size > 0
    assert (truth.roles_at(5.0)[moving] == 0).all()
    assert (truth.roles_at(25.0)[moving] == 1).all()
    assert truth.memberships_at(25.0)[moving, 1] == pytest.approx(1.0)
    assert np.allclose(truth.memberships_at(15.0).sum(axis=1), 1.0)


def test_split_and_new_theme_are_outside_the_model() -> None:
    assert split().shape == (4, 3)
    world = new_theme(at=50.0, item_rate=Rate.constant(1.0))
    _, truth = simulate(world, 100.0, seed=2)
    assert world.shape == (3, 4)
    early = truth.item_time < 50.0
    assert (truth.item_memberships[early, 3] == 0).all()
    assert (truth.item_memberships[~early, 3] > 0).mean() > 0.5
