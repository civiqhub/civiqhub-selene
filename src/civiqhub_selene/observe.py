# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Watch a computation run: its stages, its starts and its iterations, as they happen.

An observer is any callable that takes an :class:`Event`. It is installed for the
duration of a ``with`` block and sees every computation run in that block, in this
thread or task::

    from civiqhub_selene.observe import observing

    events = []
    with observing(events.append):
        LatentBlockModel(n_groups=2, n_blocks=2).estimate(votes, seed=0)

The estimators are not changed: an observer is not a setting, it enters neither the
provenance nor the fingerprint of a result, and the same computation gives the same
result with or without one. Without an observer, the engine reads one context variable
at each event and does nothing else.

An event describes the progress of the algorithm and nothing of its input: sizes,
settings, durations, counts of iterations and values of the objective. It never holds a
vote, an identifier of a voter or of an item, nor a membership.

The events of one run of an iterative estimator, in order::

    run_started                                  settings and sizes of the input
      stage_started  start                       once per start
        stage_started  initialization            the starting state
          stage_started / stage_ended  ...       stages inside it, such as spectral_embedding
        stage_ended    initialization
        iteration                                after each step, up to max_iterations
      stage_ended    start                       iterations, convergence, final objective
      stage_started  finish
      stage_ended    finish
    run_ended                                    the start kept, the total of iterations

Inner loops (the expectation-maximisation of a latent normal opinion, the iterations of
k-means) send one ``loop_ended`` event each, with their number of iterations, rather
than one event per iteration.

Every event names the Python function that ran (``function``) and, when it is known,
the cost of one call of it (``complexity``), so that a measured duration can be read
against the expected one. The letters of the complexities are those of
:data:`SYMBOLS`.

Standard library only.
"""

import contextlib
import math
import time
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "SYMBOLS",
    "Event",
    "EventKind",
    "Fact",
    "Observer",
    "Recorder",
    "emit",
    "is_observed",
    "observing",
    "stage",
]

EventKind = Literal[
    "run_started", "stage_started", "stage_ended", "iteration", "loop_ended", "run_ended"
]
"""The kinds of event, in the order a run sends them."""

Fact = int | float | str | bool | None
"""A value an event may carry: a number, a name or a flag, never an array."""

Observer = Callable[["Event"], None]
"""Anything that takes an event. An exception it raises stops the computation."""

SYMBOLS: Mapping[str, str] = {
    "M": "voters (rows of the vote matrix)",
    "P": "items (columns of the vote matrix)",
    "S": "states of a cell: the levels of the longest scale, plus the absence of a vote",
    "Q": "groups of voters",
    "L": "blocks of items",
    "C": "profiles of a voter in a mixed-membership model, Q to the power L",
    "G": "scales of the items",
    "K": "levels of a scale",
    "T": "iterations of an inner loop",
    "d": "singular vectors kept",
    "n": "rows clustered by k-means: voters or items",
    "k": "clusters of k-means: Q for the voters, L for the items",
}
"""The letters the complexities of the events use."""


@dataclass(frozen=True)
class Event:
    """One moment of a computation.

    Attributes:
        kind: What happened.
        stage: The stage concerned: ``run``, ``start``, ``initialization``,
            ``spectral_embedding``, ``spectral_clustering``, ``iteration``, ``finish``,
            or the name of an inner loop.
        function: The dotted path of the Python function that runs the stage.
        complexity: The cost of one call of that function, in the letters of
            :data:`SYMBOLS`, when it is documented.
        start: The index of the start, from 0, inside a start; otherwise ``None``.
        iteration: The index of the iteration, from 1, for an ``iteration`` event.
        elapsed_seconds: Duration of the stage, the iteration or the loop, measured
            with ``time.perf_counter``; ``None`` when a stage starts.
        facts: Sizes, settings and counts: numbers, names and flags only.
    """

    kind: EventKind
    stage: str
    function: str
    complexity: str | None = None
    start: int | None = None
    iteration: int | None = None
    elapsed_seconds: float | None = None
    facts: Mapping[str, Fact] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Return the event as a JSON-ready mapping; a number not finite becomes ``None``."""
        return {
            "kind": self.kind,
            "stage": self.stage,
            "function": self.function,
            "complexity": self.complexity,
            "start": self.start,
            "iteration": self.iteration,
            "elapsed_seconds": _finite(self.elapsed_seconds),
            "facts": {name: _finite(value) for name, value in self.facts.items()},
        }


def _finite(value: Fact) -> Fact:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


_observer: ContextVar[Observer | None] = ContextVar("civiqhub_selene_observer", default=None)


@contextlib.contextmanager
def observing(observer: Observer) -> Iterator[None]:
    """Send every event of the computations run inside the block to ``observer``.

    Blocks nest: the inner observer replaces the outer one until it ends.
    """
    if not callable(observer):
        raise TypeError(f"an observer is a callable that takes an Event, got {observer!r}")
    token = _observer.set(observer)
    try:
        yield
    finally:
        _observer.reset(token)


def is_observed() -> bool:
    """Tell whether an observer is installed, so that a costly fact is computed only then."""
    return _observer.get() is not None


def emit(event: Event) -> None:
    """Send ``event`` to the observer installed, if any."""
    observer = _observer.get()
    if observer is not None:
        observer(event)


@contextlib.contextmanager
def stage(
    name: str,
    function: str,
    *,
    complexity: str | None = None,
    start: int | None = None,
    facts: Mapping[str, Fact] | None = None,
) -> Iterator[dict[str, Fact]]:
    """Send ``stage_started`` and ``stage_ended`` around the block, timed.

    The block may add facts to the dictionary it receives; they are sent with
    ``stage_ended``. Without an observer, nothing is timed nor sent. A stage that ends
    on an exception sends no ``stage_ended``.
    """
    ended: dict[str, Fact] = dict(facts or {})
    if _observer.get() is None:
        yield ended
        return
    emit(Event("stage_started", name, function, complexity, start, facts=dict(facts or {})))
    began = time.perf_counter()
    yield ended
    emit(
        Event(
            "stage_ended",
            name,
            function,
            complexity,
            start,
            elapsed_seconds=time.perf_counter() - began,
            facts=ended,
        )
    )


@dataclass
class Recorder:
    """An observer that keeps every event, in order. For tests and notebooks.

    Example::

        recorder = Recorder()
        with observing(recorder):
            model.estimate(votes, seed=0)
        [event.kind for event in recorder.events]
    """

    events: list[Event] = field(default_factory=list)

    def __call__(self, event: Event) -> None:
        self.events.append(event)

    def of_kind(self, kind: EventKind) -> list[Event]:
        """Return the events of one kind, in order."""
        return [event for event in self.events if event.kind == kind]
