# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The online estimator: its E steps agree, its books balance, its free energy climbs."""

from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from selene_stream.align import errors, match
from selene_stream.events import EventLog, Kind
from selene_stream.online import OnlineMixedMembership, Settings, profiles, step_size
from selene_stream.references import Fit, evaluate, truth_parameters, warm_parameters
from selene_stream.run import Plan, Run, run
from selene_stream.scenarios import base
from selene_stream.simulate import Truth, simulate
from selene_stream.world import Tables, World


def _small(**settings: object) -> World:
    return base(initial_members=60, initial_items=8, **settings)  # type: ignore[arg-type]


def _stream(horizon: float = 48.0, seed: int = 3) -> tuple[EventLog, Truth]:
    return simulate(_small(), horizon, seed=seed)


def _started(settings: Settings, log: EventLog, at: float, seed: int = 0) -> OnlineMixedMembership:
    state = OnlineMixedMembership(settings, seed=seed)
    snapshot = log.snapshot(at)
    state.start(snapshot, OnlineMixedMembership.uniform_start(snapshot, settings, seed=seed))
    return state


def test_profiles_and_steps() -> None:
    table = profiles(3, 2)
    assert table.shape == (9, 2)
    assert {tuple(row) for row in table.tolist()} == {(a, b) for a in range(3) for b in range(3)}
    assert step_size(5, 10) == 1.0
    assert step_size(14, 10) == pytest.approx(0.25)
    assert step_size(14, 10, 0.5) == pytest.approx(0.5)


def test_settings_refuse_what_cannot_run() -> None:
    with pytest.raises(ValueError, match="stored"):
        Settings(n_groups=2, n_blocks=2, estep="exact", contributions="recomputed")
    with pytest.raises(ValueError, match="4096"):
        Settings(n_groups=5, n_blocks=6, estep="exact")
    assert Settings(n_groups=2, n_blocks=2, estep="exact").gain == "replace"
    assert Settings(n_groups=2, n_blocks=2).gain == "visits"


def test_sampled_sweeps_average_to_the_exact_posterior() -> None:
    """At fixed parameters, Rao-Blackwell averages of the Gibbs sweeps reach the exact E step."""
    log, _ = _stream()
    settings = Settings(n_groups=3, n_blocks=3)
    sampled = _started(settings, log, 48.0)
    exact = _started(Settings(n_groups=3, n_blocks=3, estep="exact"), log, 48.0)
    # Same parameters in both states.
    exact.theta.data[:] = sampled.theta.data
    exact.phi.data[:] = sampled.phi.data
    exact.response = sampled.response
    exact._set_law()
    cells_per_member = np.bincount(
        sampled.cell_member.data[: sampled.n_cells], minlength=sampled.n_members
    )
    rows = np.flatnonzero(cells_per_member >= 4)[:12]
    _, _, nu_exact, roles_exact, counts_exact = exact._exact(rows)
    sweeps = 3000
    roles_mean = np.zeros_like(roles_exact)
    nu_mean = np.zeros_like(nu_exact)
    counts_mean = np.zeros_like(counts_exact)
    for _ in range(sweeps):
        _, _, nu, role_statistic, counts = sampled._sweep(rows)
        roles_mean += role_statistic / sweeps
        nu_mean += nu / sweeps
        counts_mean += counts / sweeps
    assert np.abs(roles_mean - roles_exact).max() < 0.06
    assert np.abs(nu_mean - nu_exact).max() < 0.06
    assert np.abs(counts_mean - counts_exact).max() < 0.15


def test_exact_incremental_em_never_lowers_the_free_energy() -> None:
    """Neal and Hinton (1998): on a fixed table, partial E steps and M steps only raise F."""
    log, _ = _stream(horizon=36.0)
    state = _started(Settings(n_groups=3, n_blocks=2, estep="exact"), log, 36.0)
    present = state.present_members
    state.visit(present)
    state.refresh()
    snapshot = log.snapshot(36.0)
    rng = np.random.default_rng(0)
    trace = [state.free_energy()]
    for _ in range(25):
        state.visit(rng.choice(present, size=max(1, present.size // 5), replace=False))
        trace.append(state.free_energy())
        state.refresh()
        trace.append(state.free_energy())
    drops = [after - before for before, after in pairwise(trace) if after < before]
    assert not drops or min(drops) > -1e-9 * abs(trace[0])
    assert trace[-1] > trace[0]
    # F is a lower bound of the objective of the engine at the same parameters.
    objective = evaluate(snapshot, warm_parameters(state, snapshot)).objective
    assert trace[-1] <= objective + 1e-6 * abs(objective)


@pytest.mark.parametrize("contributions", ["stored", "recomputed"])
def test_shared_tables_are_the_sum_of_the_contributions(
    contributions: Literal["stored", "recomputed"],
) -> None:
    log, _ = _stream(horizon=40.0)
    settings = Settings(n_groups=3, n_blocks=2, contributions=contributions, pass_every=4)
    state = _started(settings, log, 20.0)
    state.settle(iterations=6, burn_in=2)
    for batch in log.batches(2.0, start=20.0):
        state.apply(batch)
    present = state.present_members
    if contributions == "stored":
        assert state.s_n is not None
        assert state.s_nu is not None
        np.testing.assert_allclose(state.s_counts, state.s_n.data[present].sum(axis=0), atol=1e-8)
        by_item = np.zeros_like(state.s_phi.data)
        cells = np.arange(state.n_cells)
        np.add.at(by_item, state.cell_item.data[cells], state.s_nu.data[cells])
        np.testing.assert_allclose(state.s_phi.data, by_item, atol=1e-8)
    else:
        included = np.flatnonzero(state.included.data[: state.n_members])
        c_phi, c_n = state._counts(included)
        np.testing.assert_allclose(state.c_counts, c_n, atol=1e-8)
        np.testing.assert_allclose(state.c_phi.data[: c_phi.shape[0]], c_phi, atol=1e-8)


def test_the_state_grows_with_the_stream() -> None:
    log, _ = _stream(horizon=60.0)
    state = _started(Settings(n_groups=3, n_blocks=3), log, 12.0)
    state.settle(iterations=4, burn_in=2)
    for batch in log.batches(3.0, start=12.0):
        state.apply(batch)
    assert state.present_members.size == np.count_nonzero(log.kind == Kind.JOIN)
    assert state.opened_items.size == np.count_nonzero(log.kind == Kind.OPEN)
    assert state.n_cells == np.count_nonzero(log.kind == Kind.SHOW)
    levels, shown = state.shown_matrix(state.present_members, state.opened_items)
    final = log.snapshot(log.horizon)
    assert np.array_equal(shown, final.shown)
    assert np.array_equal(levels, final.levels)
    np.testing.assert_allclose(state.voter_memberships[state.present_members].sum(axis=1), 1.0)
    np.testing.assert_allclose(state.item_memberships[state.opened_items].sum(axis=1), 1.0)
    assert state.state_bytes() > 0


def test_matching_undoes_a_permutation() -> None:
    log, truth = _stream()
    snapshot = log.snapshot(48.0)
    true_fit = truth_parameters(truth, snapshot)
    groups, blocks = [2, 0, 1], [2, 0, 1]
    # The estimate names the true group q as groups[q], the true block l as blocks[l].
    tables = true_fit.tables
    order_q, order_l = np.argsort(groups), np.argsort(blocks)
    renamed = Tables(
        vote_rate=tables.vote_rate[order_q][:, order_l],
        latent_mean=tables.latent_mean[order_q][:, order_l],
        latent_spread=tables.latent_spread[order_q][:, order_l],
    )
    estimate = Fit(
        true_fit.voter_memberships[:, order_q], true_fit.item_memberships[:, order_l], renamed
    )
    matching = match(estimate.tables, estimate.item_memberships, tables, true_fit.item_memberships)
    assert matching.groups == tuple(groups)
    assert matching.blocks == tuple(blocks)
    roles = truth.roles_at(48.0)[snapshot.members]
    role_by_block = np.zeros((roles.shape[0], 3, 3))
    for l_true in range(3):
        role_by_block[
            np.arange(roles.shape[0]), blocks[l_true], np.array(groups)[roles[:, l_true]]
        ] = 1.0
    found, _ = errors(
        estimate.tables,
        estimate.voter_memberships,
        estimate.item_memberships,
        role_by_block,
        tables,
        true_fit.voter_memberships,
        true_fit.item_memberships,
        roles,
    )
    assert found.tables == pytest.approx(0.0, abs=1e-12)
    assert found.items == pytest.approx(0.0, abs=1e-12)
    assert found.members == pytest.approx(0.0, abs=1e-12)
    assert found.roles == 1.0


def test_a_short_run_records_and_saves(tmp_path: Path) -> None:
    plan = Plan(
        settings=Settings(n_groups=3, n_blocks=3, estep="exact"),
        horizon=30.0,
        start_time=12.0,
        width=2.0,
        checkpoint_every=9.0,
        cold=False,
        start="uniform",
        settle_iterations=5,
        settle_burn_in=2,
    )
    result = run(plan, _small())
    assert len(result.batches) == 9
    assert [round(row["time"]) for row in result.checkpoints] == [12, 22, 30]
    assert {"score", "score_truth", "gain_counts", "phi_zeros", "free_energy"} <= set(
        result.batches[0]
    )
    assert {"objective_per_cell_warm", "roles_warm", "tables_truth", "label_switch"} <= set(
        result.checkpoints[-1]
    )
    assert np.isfinite(result.column("score")).all()
    path = tmp_path / "run.json"
    result.save(path)
    again = Run.load(path)
    assert again.checkpoints == result.checkpoints
    assert again.plan["settings"]["estep"] == "exact"
