# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import math
from pathlib import Path

import numpy as np

from selene_compare import explore
from selene_compare.designs import draw_design


def test_the_items_experiment_scores_every_space_without_a_label_per_item() -> None:
    tables = explore.run_items("regimes_mixed_items", 0, 60, 20)
    rows = tables["items"]
    assert len(rows) == 4 * len(explore.ITEM_SIZES)
    assert {row["space"] for row in rows} == {"histogram", "profile", "spectral", "group_histogram"}
    for row in rows:
        assert -1.0 <= row["ari_lbm"] <= 1.0
        assert 0.0 <= row["noise_share"] <= 1.0
        assert not any(isinstance(value, (list, tuple, np.ndarray)) for value in row.values())
    (mixed,) = tables["items_mixed"]
    assert mixed["mm_blocks"] == 3
    assert 0.0 <= mixed["mixedness_pure"] <= 1.0


def test_the_gradient_has_no_truth_to_score_against() -> None:
    tables = explore.run_items("gradient", 0, 60, 20)
    assert tables["items_mixed"] == []
    assert all(math.isnan(row["ari_truth"]) for row in tables["items"])


def test_the_voters_experiment_reads_camps_mixed_voters_and_half_ranks() -> None:
    (row,) = explore.run_voters("mirror_mixed_thin", 0, 60, 20)["voters"]
    assert row["true_groups"] == 3
    assert row["clusters_any_lens"] >= 1
    assert 0.0 <= row["auc_mixed_mm"] <= 1.0
    assert "corr_outlier_kept" in row
    assert -1.0 <= row["half_tau_PD"] <= 1.0
    (cloud,) = explore.run_voters("continuum", 0, 60, 20)["voters"]
    assert cloud["true_groups"] == 1
    assert "auc_mixed_mm" not in cloud


def test_masking_hides_cells_and_keeps_the_votes_of_the_others() -> None:
    votes = draw_design("regimes", 40, 10, seed=0, vote_rate=1.0).votes
    masked = explore.mask_votes(votes, 0.5, seed=0)
    shown = np.asarray(masked.shown)
    assert 0.35 < shown.mean() < 0.65
    assert np.all(np.asarray(masked.levels)[shown] == np.asarray(votes.levels)[shown])
    assert np.all(np.asarray(masked.levels)[~shown] == 0)


def test_the_bridging_experiment_compares_each_score_with_its_complete_rank() -> None:
    rows = explore.run_bridging("polarised", 0, 60, 20, (0.5,))["bridging"]
    scores = {row["score"] for row in rows}
    assert {"approval", "PD", "p-mean", "GAC polis", "GAC lbm", "PD lbm"} <= scores
    assert {row["rate"] for row in rows} == {1.0, 0.5}
    complete = [row for row in rows if row["rate"] == 1.0]
    assert all(row["tau_own"] == 1.0 for row in complete)
    partial = [row for row in rows if row["rate"] == 0.5 and row["score"] == "PD"]
    assert partial[0]["tau_own"] > 0.3


def test_the_clones_experiment_scores_each_planted_block() -> None:
    rows = explore.run_clones(0, 60, 20)["clones"]
    assert {row["variant"] for row in rows} == {"even", "skewed"}
    skewed = [row for row in rows if row["variant"] == "skewed" and row["score"] == "PD"]
    assert [row["items"] for row in skewed] == [10, 3, 3, 2, 2]


def test_tables_are_written_and_read_back(tmp_path: Path) -> None:
    rows = [
        {"case": "a", "seed": 0, "value": 0.5},
        {"case": "a", "seed": 1, "value": math.nan, "extra": 2},
        {"case": "b", "seed": 0, "value": 1.5},
    ]
    explore._write(tmp_path / "t.csv", rows)
    back = explore.load_table(tmp_path / "t.csv")
    assert back[0] == {"case": "a", "seed": 0, "value": 0.5, "extra": back[0]["extra"]}
    assert math.isnan(back[0]["extra"])
    assert back[1]["extra"] == 2
    assert math.isnan(back[1]["value"])
    assert explore.mean_by(back, ("case",), "value") == {("a",): 0.5, ("b",): 1.5}


def test_the_quick_grid_writes_every_table(tmp_path: Path) -> None:
    explore.main(["--quick", "--out", str(tmp_path)])
    names = {path.name for path in tmp_path.iterdir()}
    assert names == {
        "items.csv",
        "items_mixed.csv",
        "voters.csv",
        "bridging.csv",
        "clones.csv",
        "versions.json",
    }
    header = (tmp_path / "voters.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "voter_id" not in header
    assert "label" not in header
