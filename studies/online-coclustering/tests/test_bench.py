# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The instruments of the protocol: polishing, rates, the fixed table, zeros, the split of F."""

from itertools import pairwise

import numpy as np
import pytest

from selene_stream.events import Snapshot
from selene_stream.experiments import kappa_bounds, kappa_fit
from selene_stream.fixed import fixed_table, follow, visit_plan
from selene_stream.observe import zero_record
from selene_stream.online import OnlineMixedMembership, Settings, Start
from selene_stream.polish import decay_rate, fit_window, polish
from selene_stream.references import Fit, cold_fit
from selene_stream.run import Plan, run
from selene_stream.scenarios import arrival_phase, base, stationary
from selene_stream.simulate import simulate
from selene_stream.world import Rate, Tables


def test_decay_rate_and_window_on_a_geometric_sequence() -> None:
    values = (0.9 ** np.arange(200) * 1e-3).astype(np.float64)
    assert decay_rate(values) == pytest.approx(0.9)
    # The floor cuts the window where the values first fall under it.
    floored = np.maximum(values, 1e-14)
    start, stop, shifted = fit_window(floored, fit_from=100, floor=1e-11, min_window=30)
    assert not shifted
    assert start == 100
    assert floored[stop - 1] >= 1e-11 > floored[stop]
    assert decay_rate(floored[start:stop]) == pytest.approx(0.9)
    # When too little of the window is above the floor, the window moves back.
    start, stop, shifted = fit_window(floored, fit_from=150, floor=1e-11, min_window=30)
    assert shifted
    assert stop - start == 30


def test_kappa_bounds_and_fit() -> None:
    low, high = kappa_bounds(0.9, 0.1, 1)
    assert low == pytest.approx(0.9)
    assert high == pytest.approx(0.9)
    low, high = kappa_bounds(0.95, 0.1, 5)
    assert low < high < 1
    assert high == pytest.approx(0.95**0.2)
    # A trace whose increments decay at 0.97 per batch, with a pass every 4 batches.
    increments = 0.97 ** np.arange(120)
    s_hat = np.zeros((121, 1, 1, 1))
    s_hat[1:, 0, 0, 0] = np.cumsum(increments)
    passes = (np.arange(1, 121) % 4) == 0
    fitted = kappa_fit(s_hat, passes, 4)
    assert fitted["kappa"] == pytest.approx(0.97)
    assert fitted["kappa_period"] == pytest.approx(0.97)
    assert fitted["first_pass"] == 3


def test_fixed_table_and_visit_plan() -> None:
    table = fixed_table(stationary().tables.at(0.0), n_members=50, n_items=12, cells_per_member=4)
    assert (table.snapshot.shown.sum(axis=1) == 4).all()
    voted = table.snapshot.levels[table.snapshot.shown]
    assert np.min(voted) >= 0
    assert np.max(voted) <= 5
    assert table.roles.shape == (50, 3)
    plan = visit_plan(50, activity="zipf", per_batch=7, n_batches=20, seed=1)
    assert all(rows.size == 7 and np.unique(rows).size == 7 for rows in plan)
    with pytest.raises(ValueError, match="cells_per_member"):
        fixed_table(stationary().tables.at(0.0), n_items=5, cells_per_member=6)


def test_polish_and_contraction_on_a_fixed_table() -> None:
    """EM from a cold fit converges linearly; the online exact state contracts and F climbs."""
    table = fixed_table(stationary().tables.at(0.0), n_members=200, n_items=20, cells_per_member=8)
    snapshot = table.snapshot
    cold = cold_fit(snapshot, 3, 3, seed=0, item_concentration=1.2, max_iterations=60)
    polished = polish(snapshot, cold, item_concentration=1.2, iterations=300, fit_from=150)
    assert 0 < polished.rho < 1
    assert polished.objective >= polished.objective_start - 1e-8 * abs(polished.objective)
    full = polish(snapshot, cold, item_concentration=1.2, iterations=2000, tolerance=1e-9)
    assert full.converged
    assert full.iterations < 2000
    settings = Settings(n_groups=3, n_blocks=3, estep="exact", item_concentration=1.2, pass_every=3)
    state = OnlineMixedMembership(settings, seed=0)
    theta = 0.5 * cold.voter_memberships + 0.5 / 3
    state.start(snapshot, Start(theta, cold.item_memberships, cold.tables.parameters()))
    state.visit(state.present_members, sweeps=1, step=1.0)
    state.refresh()
    plan = visit_plan(200, activity="uniform", per_batch=40, n_batches=40, seed=2)
    trace = follow(state, plan, pass_every=3, track_free_energy=True, visit_one_by_one=True)
    energy = np.array(trace.free_energy)
    assert (np.diff(energy) > -1e-9 * np.abs(energy[:-1])).all()
    assert trace.passes.sum() == 13
    assert np.isnan(trace.visited_share[trace.passes]).all()
    assert trace.visited_share[~trace.passes] == pytest.approx(0.2)
    increments = np.abs(np.diff(trace.s_hat, axis=0)).sum(axis=(1, 2, 3))
    assert increments[-3:].max() < increments[:3].max()


def test_split_of_the_free_energy_on_a_stream() -> None:
    """With the exact E step, what the algorithm adds to F over a batch is never negative."""
    plan = Plan(
        settings=Settings(n_groups=3, n_blocks=2, estep="exact"),
        horizon=40.0,
        start_time=16.0,
        width=2.0,
        cold=False,
        start="uniform",
        settle_iterations=8,
        settle_burn_in=2,
        checkpoint_times=(),
        track_free_energy=True,
        track_labels=True,
    )
    result = run(plan, base(initial_members=60, initial_items=8))
    before = result.column("free_energy_before")
    events = result.column("free_energy_after_events")
    after = result.column("free_energy")
    algorithm = after - events
    assert (algorithm > -1e-9 * np.abs(after)).all()
    assert np.isfinite(before).all()
    assert np.isfinite(events).all()
    # The free energy after a batch is the one before the next.
    for row, following in pairwise(result.batches):
        assert following["free_energy_before"] == pytest.approx(row["free_energy"], rel=1e-12)
    assert {"visited_share", "pass", "label_groups", "label_change"} <= set(result.batches[0])
    share = result.column("visited_share")
    assert ((share >= 0) & (share <= 1)).all()


def test_a_member_who_joins_without_a_cell_does_not_lower_the_algorithmic_part() -> None:
    """Members who join and are shown nothing enter F with the events, not at a pass.

    Their prior term, (alpha - 1) sum_q log theta_iq, is negative: counted when a pass
    first visits them, it read as a decrease of F by the algorithm (the 11 decreases of the
    first reading of P1 on the stream, PROTOCOL.md, deviation 1).
    """
    world = base(
        initial_members=30, initial_items=8, member_rate=Rate.constant(8.0), activity_mean=0.02
    )
    log, _ = simulate(world, 30.0, seed=3)
    settings = Settings(n_groups=3, n_blocks=2, estep="exact", pass_every=4)
    state = OnlineMixedMembership(settings, seed=0)
    snapshot = log.snapshot(6.0)
    state.start(snapshot, OnlineMixedMembership.uniform_start(snapshot, settings, seed=0))
    state.settle(iterations=6, burn_in=2)
    without_cells = 0
    for batch in log.batches(1.0, start=6.0):
        state.apply(batch, track_free_energy=True)
        after = state.free_energy()
        assert after - state.free_energy_after_events > -1e-9 * abs(after)
        present = state.present_members
        without_cells = max(
            without_cells, sum(not state.member_cells[row] for row in present.tolist())
        )
    assert without_cells > 10


def test_setpoints_are_recorded_on_a_stream() -> None:
    plan = Plan(
        settings=Settings(n_groups=3, n_blocks=2, estep="sampled", item_concentration=1.2),
        horizon=30.0,
        start_time=16.0,
        width=2.0,
        cold=False,
        start="uniform",
        settle_iterations=8,
        settle_burn_in=2,
        checkpoint_times=(),
        polish_every=2,
        polish_iterations=30,
        polish_fit_from=10,
        full_polish_batches=(4,),
        full_polish_budget=60,
    )
    result = run(plan, base(initial_members=60, initial_items=8))
    assert [row["batch"] for row in result.setpoints] == [2, 4, 6]
    point = result.setpoints[1]
    assert point["e"] >= 0
    assert len(point["s_pol"]) == 3 * 2 * 6
    assert {"e_full", "full_iterations", "full_gap", "label_groups"} <= set(point)
    assert "e_full" not in result.setpoints[0]


def test_zeros_are_sorted_against_a_matched_cold_fit() -> None:
    tables = Tables(
        vote_rate=[[0.5, 0.5], [0.5, 0.5]],
        latent_mean=[[1.0, 5.0], [5.0, 1.0]],
        latent_spread=[[0.7, 0.7], [0.7, 0.7]],
    )
    swapped = Tables(tables.vote_rate[:, ::-1], tables.latent_mean[:, ::-1], tables.latent_spread)
    warm_phi = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
    # The cold fit names the blocks the other way round.
    cold_phi = np.array([[1.0, 0.0], [1.0, 0.2], [1.0, 1e-6], [0.5, 0.5]])
    warm = Fit(np.full((2, 2), 0.5), warm_phi, tables)
    cold = Fit(np.full((2, 2), 0.5), cold_phi, swapped)
    snapshot = Snapshot(
        0.0,
        np.arange(2),
        np.arange(4),
        np.zeros((2, 4), dtype=np.int64),
        np.ones((2, 4), dtype=np.bool_),
    )
    found = zero_record(warm, cold, snapshot)
    assert found["zeros_warm"] == 3
    assert (found["zeros_target"], found["zeros_spurious"], found["zeros_between"]) == (1, 1, 1)
    assert found["zeros_spurious_pairs"] == [[1, 0]]


def test_the_arrival_phase_ends_and_can_be_sorted() -> None:
    world = arrival_phase(sorted_order=True, initial_members=10, rate=3.0, until=20.0)
    _log, truth = simulate(world, 40.0, seed=4)
    assert np.max(truth.member_time) <= 20.0
    main = truth.member_memberships.argmax(axis=1)
    assert (np.diff(main) >= 0).all()
    shuffled = arrival_phase(sorted_order=False, initial_members=10, rate=3.0, until=20.0)
    _, other = simulate(shuffled, 40.0, seed=4)
    assert (np.diff(other.member_memberships.argmax(axis=1)) < 0).any()
