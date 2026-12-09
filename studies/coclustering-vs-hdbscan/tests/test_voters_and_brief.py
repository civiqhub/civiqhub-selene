# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from selene_compare.brief import bridging_brief, format_brief
from selene_compare.designs import draw_ideal_points
from selene_compare.voters import VOTER_LENSES, camps_seen, voter_lens


def test_each_lens_gives_one_point_per_voter() -> None:
    votes, _, _, _ = draw_ideal_points(80, 20, seed=0, vote_rate=0.7)
    for lens in VOTER_LENSES:
        points = voter_lens(votes, lens)
        assert points.shape[0] == 80
        assert np.isfinite(points).all()
    assert voter_lens(votes, "pca2").shape[1] == 2
    with pytest.raises(ValueError, match="unknown lens"):
        voter_lens(votes, "tsne")


def test_hdbscan_sees_two_camps_through_one_axis_and_none_in_a_cloud() -> None:
    camps, _, _, _ = draw_ideal_points(300, 60, seed=0, vote_rate=0.7)
    cloud, _, _, _ = draw_ideal_points(300, 60, seed=0, camps=False, vote_rate=0.7)
    assert camps_seen(camps)["pca1"] == 2
    assert max(camps_seen(cloud).values()) == 1


RATES = np.array(
    [
        [0.9, 0.9, 0.8, 0.9, 0.2, 0.1, 0.1, 0.1],
        [0.9, 0.8, 0.2, 0.5, 0.1, 0.2, 0.5, 0.5],
        [0.8, 0.9, 0.5, 0.6, 0.1, 0.1, 0.5, 0.4],
    ]
)
BLOCK_OF_ITEM = np.array([0, 0, 1, 1, 2, 2, 3, 3])


def test_the_brief_names_the_kind_of_each_block() -> None:
    brief = bridging_brief(RATES, np.array([0.4, 0.4, 0.2]), BLOCK_OF_ITEM)
    assert [reading.kind for reading in brief.blocks] == [
        "common ground",
        "fault line",
        "no support",
        "fault line",
    ]
    assert brief.blocks[1].n_items == 2
    assert brief.blocks[1].rates == pytest.approx((0.85, 0.35, 0.55))


def test_the_brief_orders_the_fault_lines_and_lists_near_bridges() -> None:
    brief = bridging_brief(RATES, np.array([0.4, 0.4, 0.2]), BLOCK_OF_ITEM, top=1)
    first = brief.fault_lines[0]
    assert first.groups == (0, 1)
    assert first.disagreement >= brief.fault_lines[-1].disagreement
    assert first.split_blocks == (1, 3)
    assert first.shared_blocks == (0,)
    assert brief.near_bridges == {1: ((3, 0.5),), 3: ((6, 0.1),)}


def test_the_brief_reads_as_text_without_any_voter() -> None:
    brief = bridging_brief(RATES, np.array([0.4, 0.4, 0.2]), BLOCK_OF_ITEM)
    text = format_brief(brief, ("camp A", "camp B", "centre"))
    assert "camp A 40%" in text
    assert "block 1 (2 items)" in text
    assert "camp A / camp B: disagreement" in text
    assert "voter" not in text
