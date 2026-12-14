# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The live replay: a saved stream replays the same events, and the same frames."""

from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from selene_stream.align import Matching
from selene_stream.events import Kind
from selene_stream.live import (
    SWITCH_MARGIN,
    Frame,
    Stream,
    _sticky_match,
    clear_tables,
    draw_stream,
    estimator,
    replay,
)

STREAM_DATA = Path(__file__).resolve().parent.parent / "data" / "live_stream.npz"


@pytest.fixture(scope="module")
def stream() -> Stream:
    return draw_stream(
        horizon=30.0,
        seed=0,
        initial_members=20,
        member_rate=1.0,
        initial_items=15,
        item_rate=0.2,
    )


@pytest.fixture(scope="module")
def frames(stream: Stream) -> list[Frame]:
    return list(replay(stream, estimator("stored"), start=6.0, width=2.0))


def test_clear_tables_part_every_two_groups_on_two_blocks() -> None:
    signs = np.sign(clear_tables().latent_mean - 3.0)
    for a, b in permutations(range(3), 2):
        assert (signs[a] != signs[b]).sum() == 2


def test_a_saved_stream_loads_the_same_events_and_truth(stream: Stream, tmp_path: Path) -> None:
    path = tmp_path / "stream.npz"
    stream.save(path)
    loaded = Stream.load(path)
    for name in ("time", "kind", "member", "item", "level"):
        np.testing.assert_array_equal(getattr(loaded.log, name), getattr(stream.log, name))
    assert loaded.log.horizon == stream.log.horizon
    assert loaded.recipe == stream.recipe
    np.testing.assert_array_equal(loaded.truth.member_memberships, stream.truth.member_memberships)
    np.testing.assert_array_equal(loaded.truth.cell_block, stream.truth.cell_block)
    np.testing.assert_array_equal(
        loaded.truth.tables.at(10.0).latent_mean, stream.truth.tables.at(10.0).latent_mean
    )
    # The recipe draws it again.
    again = draw_stream(**loaded.recipe)
    np.testing.assert_array_equal(again.log.time, stream.log.time)


def test_the_committed_stream_is_the_one_its_recipe_draws() -> None:
    loaded = Stream.load(STREAM_DATA)
    assert loaded.recipe["scenario"] == "S0"
    again = draw_stream(**loaded.recipe)
    for name in ("time", "kind", "member", "item", "level"):
        np.testing.assert_array_equal(getattr(again.log, name), getattr(loaded.log, name))


def test_a_replay_yields_a_frame_per_batch(stream: Stream, frames: list[Frame]) -> None:
    assert [frame.batch for frame in frames] == list(range(len(frames)))
    assert frames[0].time == 6.0
    assert frames[-1].time == pytest.approx(stream.horizon)
    log = stream.log
    for frame in frames:
        upto = np.searchsorted(log.time, frame.time, "right")
        assert frame.votes_so_far == np.count_nonzero(log.kind[:upto] == Kind.VOTE)
        joined = np.unique(log.member[:upto][log.kind[:upto] == Kind.JOIN])
        np.testing.assert_array_equal(frame.members, joined)
        np.testing.assert_allclose(frame.theta.sum(axis=1), 1.0)
        np.testing.assert_allclose(frame.phi.sum(axis=1), 1.0)
        assert frame.latent_mean.shape == frame.true_latent_mean.shape == (3, 3)
        assert 0.0 <= frame.table_error <= 1.0
    assert sum(frame.votes for frame in frames) == frames[-1].votes_so_far - frames[0].votes_so_far


def test_two_replays_yield_the_same_frames(stream: Stream, frames: list[Frame]) -> None:
    again = list(replay(stream, estimator("stored"), start=6.0, width=2.0))
    assert len(again) == len(frames)
    assert all(a.same_as(b) for a, b in zip(again, frames, strict=True))
    other = list(replay(stream, estimator("stored"), start=6.0, width=2.0, seed=1))
    assert not all(a.same_as(b) for a, b in zip(other, frames, strict=True))


def test_replay_stops_at_until(stream: Stream) -> None:
    frames = list(replay(stream, estimator("exact"), start=6.0, begin="uniform", until=10.0))
    assert [frame.time for frame in frames] == [6.0, 7.0, 8.0, 9.0, 10.0]


def test_the_names_follow_the_truth_and_do_not_flicker() -> None:
    rng = np.random.default_rng(0)
    true_laws = rng.dirichlet(np.ones(6), size=(3, 3))
    true_phi = rng.dirichlet(np.ones(3), size=20)
    groups, blocks = (2, 0, 1), (1, 2, 0)
    # The estimate holds the true group q at row groups[q], the true block l at column
    # blocks[l].
    laws = np.empty_like(true_laws)
    laws[np.ix_(groups, blocks)] = true_laws
    phi = np.empty_like(true_phi)
    phi[:, blocks] = true_phi
    found = _sticky_match(laws, true_laws, phi, true_phi, None)
    assert (found.groups, found.blocks) == (groups, blocks)
    assert found.distance == pytest.approx(0.0)
    # A previous matching a little worse than the best is kept; a much worse one is not.
    noisy = laws + rng.normal(0.0, 1e-3, size=laws.shape)
    best = _sticky_match(noisy, true_laws, phi, true_phi, None)
    near = Matching(best.groups, best.blocks, best.distance)
    assert _sticky_match(noisy, true_laws, phi, true_phi, near).groups == best.groups
    far = Matching((0, 1, 2), (0, 1, 2), 1.0)
    assert _sticky_match(noisy, true_laws, phi, true_phi, far).groups == best.groups
    assert SWITCH_MARGIN < 0.1


def test_the_view_draws_and_animates(stream: Stream, frames: list[Frame], tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from selene_stream.view import LiveView, animate, png

    view = LiveView(stream, title="test", start=6.0, dpi=40)
    for frame in frames[:-1]:
        view.record(frame)
    view.draw(frames[-1])
    assert len(view.history) == len(frames)
    assert "day 2, 06:00" in view.header.get_text()
    assert png(view.figure).startswith(b"\x89PNG")
    # A frame earlier than the last one starts a new history.
    view.draw(frames[0])
    assert len(view.history) == 1
    animation = animate(stream, frames, every=4, dpi=30)
    path = tmp_path / "live.gif"
    animation.save(path, writer="pillow", fps=4)
    shown = [frame for frame in frames if frame.batch % 4 == 0]
    from PIL import Image

    with Image.open(path) as image:
        assert getattr(image, "n_frames", 1) == len(shown) + (shown[-1] is not frames[-1])
