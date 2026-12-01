# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The observer of a computation: what it sees, and that it changes nothing."""

import importlib
import json
import math
from collections import Counter
from typing import Any

import pytest

from civiqhub_selene.observe import (
    SYMBOLS,
    Event,
    Fact,
    Recorder,
    emit,
    is_observed,
    observing,
    stage,
)

# The events of the engine itself ------------------------------------------------------


def test_no_observer_is_installed_by_default() -> None:
    assert not is_observed()
    emit(Event("run_started", "run", "nowhere"))


def test_an_observer_sees_the_events_of_its_block_only() -> None:
    recorder = Recorder()
    with observing(recorder):
        assert is_observed()
        emit(Event("run_started", "run", "here"))
    emit(Event("run_ended", "run", "here"))
    assert [event.kind for event in recorder.events] == ["run_started"]
    assert not is_observed()


def test_observers_nest_and_the_inner_one_wins() -> None:
    outer, inner = Recorder(), Recorder()
    with observing(outer):
        with observing(inner):
            emit(Event("iteration", "iteration", "f", iteration=1))
        emit(Event("iteration", "iteration", "f", iteration=2))
    assert [event.iteration for event in inner.events] == [1]
    assert [event.iteration for event in outer.events] == [2]


def test_an_observer_is_a_callable() -> None:
    with pytest.raises(TypeError, match="callable"), observing("events"):  # type: ignore[arg-type]
        pass


def test_a_stage_is_timed_and_carries_the_facts_its_block_adds() -> None:
    recorder = Recorder()
    with (
        observing(recorder),
        stage("finish", "m.f", complexity="O(M)", start=2, facts={"a": 1}) as facts,
    ):
        facts["b"] = True
    started, ended = recorder.events
    assert (started.kind, started.stage, started.start, started.elapsed_seconds) == (
        "stage_started",
        "finish",
        2,
        None,
    )
    assert started.facts == {"a": 1}
    assert ended.kind == "stage_ended"
    assert ended.complexity == "O(M)"
    assert ended.facts == {"a": 1, "b": True}
    assert ended.elapsed_seconds is not None
    assert ended.elapsed_seconds >= 0


def test_a_stage_without_observer_sends_nothing_and_still_runs() -> None:
    with stage("finish", "m.f") as facts:
        facts["ran"] = True
    assert facts == {"ran": True}


def test_an_event_is_written_as_json_without_a_number_that_is_not_finite() -> None:
    event = Event(
        "iteration",
        "iteration",
        "m.f",
        start=0,
        iteration=1,
        elapsed_seconds=0.5,
        facts={"objective": -math.inf, "gain": math.nan, "name": "x"},
    )
    written = json.loads(json.dumps(event.to_dict(), allow_nan=False))
    assert written["facts"] == {"objective": None, "gain": None, "name": "x"}
    assert written["elapsed_seconds"] == 0.5


def test_the_symbols_name_every_letter_once() -> None:
    assert all(len(letter) == 1 for letter in SYMBOLS)
    assert {"M", "P", "S", "Q", "L", "C"} <= set(SYMBOLS)


# The events of the block models -------------------------------------------------------

np = pytest.importorskip("numpy")

from civiqhub_selene.blocks import (  # noqa: E402
    LatentBlockModel,
    MixedMembershipBlockModel,
    SpectralStart,
)
from civiqhub_selene.blocks.synthetic import make_votes, single_memberships  # noqa: E402

VOTES, _TRUTH = make_votes(single_memberships((12, 10, 8)), single_memberships((5, 5)), seed=3)


def _watched(model: object, seed: int = 0) -> tuple[object, Recorder]:
    recorder = Recorder()
    with observing(recorder):
        result = model.estimate(VOTES, seed=seed)  # type: ignore[attr-defined]
    return result, recorder


def _int(value: Fact) -> int:
    assert isinstance(value, int)
    return value


def _resolve(dotted: str) -> object:
    """Return the object a dotted path names: a module, then attributes."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            target: object = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        for name in parts[cut:]:
            target = getattr(target, name)
        return target
    raise AssertionError(f"{dotted} names nothing")


MODELS: list[Any] = [
    LatentBlockModel(n_groups=3, n_blocks=2, n_starts=3, max_iterations=30),
    LatentBlockModel(
        n_groups=3, n_blocks=2, n_starts=2, max_iterations=30, initialization=SpectralStart()
    ),
    MixedMembershipBlockModel(n_groups=2, n_blocks=2, n_starts=2, max_iterations=15),
]


@pytest.mark.blocks
@pytest.mark.parametrize("model", MODELS, ids=["single", "spectral", "mixed"])
def test_watching_a_computation_does_not_change_its_result(model: object) -> None:
    alone = model.estimate(VOTES, seed=5)  # type: ignore[attr-defined]
    watched, recorder = _watched(model, seed=5)
    assert recorder.events
    assert watched.provenance.fingerprint() == alone.provenance.fingerprint()  # type: ignore[attr-defined]
    assert watched.value.objective == alone.value.objective  # type: ignore[attr-defined]
    assert watched.value.history == alone.value.history  # type: ignore[attr-defined]


@pytest.mark.blocks
@pytest.mark.parametrize("model", MODELS, ids=["single", "spectral", "mixed"])
def test_a_run_sends_its_starts_iterations_and_finish_in_order(model: object) -> None:
    result, recorder = _watched(model)
    events = recorder.events
    assert events[0].kind == "run_started"
    assert events[-1].kind == "run_ended"
    n_starts = model.n_starts  # type: ignore[attr-defined]
    starts = [e for e in events if e.stage == "start" and e.kind == "stage_ended"]
    assert [e.start for e in starts] == list(range(n_starts))
    for ended in starts:
        iterations = [e for e in recorder.of_kind("iteration") if e.start == ended.start]
        assert [e.iteration for e in iterations] == list(
            range(1, _int(ended.facts["n_iterations"]) + 1)
        )
        assert all(e.elapsed_seconds is not None and e.elapsed_seconds >= 0 for e in iterations)
    total = sum(_int(e.facts["n_iterations"]) for e in starts)
    assert events[-1].facts["n_iterations"] == total
    kept = _int(events[-1].facts["kept_start"])
    assert starts[kept].facts["n_iterations"] == result.value.history.n_iterations  # type: ignore[attr-defined]
    assert [e.stage for e in events if e.stage == "finish"] == ["finish", "finish"]
    opened = Counter((e.stage, e.start) for e in recorder.of_kind("stage_started"))
    closed = Counter((e.stage, e.start) for e in recorder.of_kind("stage_ended"))
    assert opened == closed


@pytest.mark.blocks
def test_a_run_reports_its_shape_sizes_and_settings() -> None:
    _, recorder = _watched(MODELS[0])
    facts = recorder.events[0].facts
    assert facts["method"] == "latent_block_model"
    assert (facts["n_groups"], facts["n_blocks"]) == (3, 2)
    assert (facts["n_voters"], facts["n_items"], facts["n_cells"]) == (30, 10, 300)
    assert facts["n_votes"] == VOTES.n_votes
    assert facts["n_starts"] == 3
    assert facts["max_iterations"] == 30
    assert facts["initialization"] == "RandomStart"
    assert facts["response_model"] == "OrdinalProbit"


@pytest.mark.blocks
@pytest.mark.parametrize("model", MODELS, ids=["single", "spectral", "mixed"])
def test_an_event_holds_no_identifier_of_a_voter_or_an_item(model: object) -> None:
    _, recorder = _watched(model)
    names = {str(name) for name in (*VOTES.voters, *VOTES.items)}
    for event in recorder.events:
        written = json.dumps(event.to_dict(), allow_nan=False)
        values = [v for v in event.facts.values() if isinstance(v, str)]
        assert not names & set(values), written
        assert all(not isinstance(v, (list, tuple, dict)) for v in event.facts.values())


@pytest.mark.blocks
@pytest.mark.parametrize("model", MODELS, ids=["single", "spectral", "mixed"])
def test_every_event_names_a_function_that_exists(model: object) -> None:
    _, recorder = _watched(model)
    for function in {event.function for event in recorder.events}:
        assert callable(_resolve(function)), function


@pytest.mark.blocks
@pytest.mark.parametrize("model", MODELS, ids=["single", "spectral", "mixed"])
def test_the_iterations_and_the_finish_carry_their_complexity(model: object) -> None:
    _, recorder = _watched(model)
    for event in recorder.events:
        if event.stage in {"iteration", "initialization", "finish"}:
            assert event.complexity is not None, event
            assert event.complexity.startswith("O("), event


@pytest.mark.blocks
def test_the_spectral_start_reports_its_decomposition_once_then_the_cache() -> None:
    votes, _ = make_votes(single_memberships((9, 9, 7)), single_memberships((4, 3)), seed=11)
    recorder = Recorder()
    model = LatentBlockModel(
        n_groups=2, n_blocks=2, n_starts=3, max_iterations=5, initialization=SpectralStart()
    )
    with observing(recorder):
        model.estimate(votes, seed=0)
    embeddings = [e for e in recorder.of_kind("stage_ended") if e.stage == "spectral_embedding"]
    assert [e.facts["cached"] for e in embeddings] == [False, True, True]
    clusterings = [e for e in recorder.of_kind("stage_ended") if e.stage == "spectral_clustering"]
    assert len(clusterings) == 3
    loops = {e.stage for e in recorder.of_kind("loop_ended")}
    assert {"kmeans_lloyd", "latent_normal_em"} <= loops


@pytest.mark.blocks
def test_an_inner_loop_reports_its_iterations_and_its_convergence() -> None:
    _, recorder = _watched(MODELS[0])
    loops = [e for e in recorder.of_kind("loop_ended") if e.stage == "latent_normal_em"]
    assert loops
    for loop in loops:
        n = _int(loop.facts["n_iterations"])
        assert 1 <= n <= _int(loop.facts["max_iterations"])
        assert isinstance(loop.facts["converged"], bool)
        assert loop.complexity is not None


@pytest.mark.blocks
def test_an_observer_that_raises_stops_the_computation() -> None:
    def broken(_event: Event) -> None:
        raise RuntimeError("full")

    with pytest.raises(RuntimeError, match="full"), observing(broken):
        MODELS[0].estimate(VOTES, seed=0)
