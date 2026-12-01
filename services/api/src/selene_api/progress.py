# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The progress of a computation, from the events of the engine to the metrics.

The computation process installs :func:`civiqhub_selene.observe.observing` around the
engine and writes each event as one JSON line on a pipe of its own, never on its
standard output, which carries the result alone (:class:`ProgressWriter`). The server
reads that pipe while the computation runs and turns the events into metrics
(:class:`ProgressMetrics`): how long each stage of the algorithm takes, how many
iterations a start needs and whether it converges, how many iterations the inner loops
need, and where the running computation stands now.

The server trusts nothing it reads from the pipe: a line longer than
:data:`MAX_LINE_BYTES`, a line that is not a JSON object, an unknown kind of event or
a value of the wrong type is dropped. Every label takes its value from a closed set:
the stage, the model, the inner loop, a class of shape (``Q x L``) and a class of size
(cells). No label carries a job, a count, a voter or an item; the exact sizes of the
running computation are gauge values, never labels, and they return to zero when it
ends.
"""

import contextlib
import json
import os
import re
import time
from collections.abc import Mapping
from typing import Any, BinaryIO

__all__ = [
    "INNER_LOOPS",
    "MAX_LINE_BYTES",
    "MODELS",
    "QUANTITIES",
    "STAGES",
    "ProgressMetrics",
    "ProgressWriter",
    "shape_class",
    "size_class",
]

MAX_LINE_BYTES = 4096
"""Longest line of progress read; a longer one is dropped."""

STAGES = (
    "run",
    "start",
    "initialization",
    "spectral_embedding",
    "spectral_embedding_cached",
    "spectral_clustering",
    "iteration",
    "finish",
)
"""The stages measured. ``spectral_embedding_cached`` is a decomposition read from the cache."""

MODELS = ("latent_block_model", "mixed_membership_block_model")
"""The models named in a label; any other is ``other``."""

INNER_LOOPS = ("latent_normal_em", "kmeans_lloyd")
"""The inner loops measured; any other is ``other``."""

QUANTITIES = (
    "n_groups",
    "n_blocks",
    "n_voters",
    "n_items",
    "n_cells",
    "n_votes",
    "n_states",
    "n_scales",
    "n_starts",
    "max_iterations",
    "start",
    "iteration",
    "iterations_done",
    "started_at_seconds",
)
"""What :class:`ProgressMetrics` tells of the running computation, as gauge values."""

_FUNCTION = re.compile(r"^civiqhub_selene(\.[A-Za-z_][A-Za-z0-9_]*){1,8}$")
_COMPLEXITY = re.compile(r"^O\([^\n\"]{1,200}$")

_KINDS = frozenset(
    {"run_started", "stage_started", "stage_ended", "iteration", "loop_ended", "run_ended"}
)


def _bucket(value: int, edges: tuple[int, ...], names: tuple[str, ...]) -> str:
    for edge, name in zip(edges, names, strict=False):
        if value <= edge:
            return name
    return names[-1]


def shape_class(n_groups: int, n_blocks: int) -> str:
    """Return the class of a shape, such as ``3-4x1-2``: 16 values at most."""
    edges, names = (2, 4, 8), ("1-2", "3-4", "5-8", "9+")
    return f"{_bucket(n_groups, edges, names)}x{_bucket(n_blocks, edges, names)}"


def size_class(n_cells: int) -> str:
    """Return the class of a size, in cells of the vote matrix: 5 values."""
    return _bucket(
        n_cells,
        (999, 9_999, 99_999, 999_999),
        ("<1k", "1k-10k", "10k-100k", "100k-1M", ">=1M"),
    )


class ProgressWriter:
    """The observer of the computation process: one JSON line per event, on a pipe.

    Writing never stops the computation: once the pipe fails (the server is gone or
    stopped reading), every later event is dropped. A line longer than
    :data:`MAX_LINE_BYTES` is not written.
    """

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self._broken = False

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> "ProgressWriter | None":
        """Open the pipe named by ``SELENE_WORKER_PROGRESS_FD``, if any."""
        descriptor = environ.get("SELENE_WORKER_PROGRESS_FD")
        if not descriptor or not descriptor.isdigit():
            return None
        try:
            return cls(os.fdopen(int(descriptor), "wb", buffering=0))
        except OSError:
            return None

    def __call__(self, event: Any) -> None:
        if self._broken:
            return
        line = json.dumps(event.to_dict(), allow_nan=False, separators=(",", ":")).encode()
        if len(line) >= MAX_LINE_BYTES:
            return
        try:
            self._stream.write(line + b"\n")
        except OSError:
            self._broken = True

    def close(self) -> None:
        """Close the pipe; the server then reads its end."""
        with contextlib.suppress(OSError):
            self._stream.close()


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
        return None
    return float(value)


class ProgressMetrics:
    """Turn the progress lines of one computation process at a time into metrics.

    The runner calls :meth:`begin` when a process starts, :meth:`line` for each line
    it reads, and :meth:`end` once the process has ended, whatever the outcome.

    Args:
        metrics: The :class:`~selene_api.metrics.Metrics` of the instance.
        clock: Wall clock, for the start time of the running computation.
    """

    def __init__(self, metrics: Any, clock: Any = time.time) -> None:
        self._metrics = metrics
        self._clock = clock
        self._model = "other"
        self._shape = shape_class(1, 1)
        self._size = size_class(0)
        self._stages: list[str] = []
        self._iterations_done = 0
        self._described: dict[tuple[str, str], tuple[str, str]] = {}
        self.dropped = 0
        self.end()

    # The runner ------------------------------------------------------------------------

    def begin(self, kind: str) -> None:
        """A computation process starts."""
        self.end()
        self._metrics.compute_current.labels("started_at_seconds").set(self._clock())

    def line(self, raw: bytes) -> None:
        """Read one line of progress; drop it if it is not a valid event."""
        if len(raw) > MAX_LINE_BYTES:
            self.dropped += 1
            return
        try:
            event = json.loads(raw)
        except ValueError:
            self.dropped += 1
            return
        if not isinstance(event, dict) or event.get("kind") not in _KINDS:
            self.dropped += 1
            return
        facts = event.get("facts")
        if not isinstance(facts, dict):
            facts = {}
        handler = getattr(self, "_" + event["kind"])
        handler(event, facts)
        self._describe(event)

    def end(self) -> None:
        """The process has ended: nothing runs any more."""
        self._stages = []
        self._iterations_done = 0
        for quantity in QUANTITIES:
            self._metrics.compute_current.labels(quantity).set(0)
        for stage in STAGES:
            self._metrics.compute_stage.labels(stage).set(0)

    # The events ------------------------------------------------------------------------

    def _run_started(self, event: dict[str, Any], facts: dict[str, Any]) -> None:
        method = facts.get("method")
        self._model = method if method in MODELS else "other"
        groups, blocks = _int(facts.get("n_groups")) or 1, _int(facts.get("n_blocks")) or 1
        self._shape = shape_class(groups, blocks)
        self._size = size_class(_int(facts.get("n_cells")) or 0)
        for quantity in QUANTITIES[:10]:
            value = _int(facts.get(quantity))
            if value is not None:
                self._metrics.compute_current.labels(quantity).set(value)
        self._metrics.compute_runs.labels(self._model, self._shape, self._size).inc()
        self._enter("run")

    def _stage_started(self, event: dict[str, Any], facts: dict[str, Any]) -> None:
        stage = event.get("stage")
        if stage not in STAGES:
            return
        start = _int(event.get("start"))
        if stage == "start" and start is not None:
            self._metrics.compute_current.labels("start").set(start)
            self._metrics.compute_current.labels("iteration").set(0)
        self._enter(stage)

    def _stage_ended(self, event: dict[str, Any], facts: dict[str, Any]) -> None:
        stage = event.get("stage")
        if stage not in STAGES:
            return
        self._leave(stage)
        measured = stage
        if stage == "spectral_embedding" and facts.get("cached") is True:
            measured = "spectral_embedding_cached"
        seconds = _seconds(event.get("elapsed_seconds"))
        if seconds is not None:
            self._metrics.stage_duration.labels(self._model, measured).observe(seconds)
        if stage == "start":
            iterations = _int(facts.get("n_iterations"))
            converged = "true" if facts.get("converged") is True else "false"
            self._metrics.compute_starts.labels(self._model, converged).inc()
            if iterations is not None:
                self._metrics.iterations_per_start.labels(self._model, converged).observe(
                    iterations
                )

    def _iteration(self, event: dict[str, Any], facts: dict[str, Any]) -> None:
        self._iterations_done += 1
        self._metrics.compute_current.labels("iterations_done").set(self._iterations_done)
        index = _int(event.get("iteration"))
        if index is not None:
            self._metrics.compute_current.labels("iteration").set(index)
        self._metrics.compute_iterations.labels(self._model).inc()
        seconds = _seconds(event.get("elapsed_seconds"))
        if seconds is not None:
            self._metrics.iteration_duration.labels(self._model, self._shape, self._size).observe(
                seconds
            )

    def _loop_ended(self, event: dict[str, Any], facts: dict[str, Any]) -> None:
        loop = event.get("stage")
        loop = loop if loop in INNER_LOOPS else "other"
        iterations = _int(facts.get("n_iterations"))
        if iterations is not None:
            self._metrics.inner_loop_iterations.labels(loop).observe(iterations)
        seconds = _seconds(event.get("elapsed_seconds"))
        if seconds is not None:
            self._metrics.inner_loop_duration.labels(loop).observe(seconds)

    def _run_ended(self, event: dict[str, Any], facts: dict[str, Any]) -> None:
        self._leave("run")
        seconds = _seconds(event.get("elapsed_seconds"))
        if seconds is not None:
            self._metrics.stage_duration.labels(self._model, "run").observe(seconds)

    # The code behind each stage -------------------------------------------------------

    def _describe(self, event: dict[str, Any]) -> None:
        """Keep one ``selene_compute_stage_info`` series per model and stage.

        The function and the cost come from the engine; they are kept only when they
        look like a dotted path of the engine and a cost, and they replace the
        previous series of the same model and stage.
        """
        stage = event.get("stage")
        if event.get("kind") not in {"stage_ended", "iteration", "loop_ended"}:
            return
        if stage not in STAGES and stage not in INNER_LOOPS:
            return
        if event.get("stage") == "spectral_embedding" and event.get("kind") != "stage_ended":
            return
        function, complexity = event.get("function"), event.get("complexity") or ""
        if not isinstance(function, str) or not _FUNCTION.fullmatch(function):
            return
        if not isinstance(complexity, str) or (complexity and not _COMPLEXITY.match(complexity)):
            return
        model = self._model if stage not in INNER_LOOPS else "any"
        key = (model, stage)
        described = (function, complexity)
        previous = self._described.get(key)
        if previous == described:
            return
        if previous is not None:
            with contextlib.suppress(KeyError):
                self._metrics.stage_info.remove(model, stage, *previous)
        self._metrics.stage_info.labels(model, stage, *described).set(1)
        self._described[key] = described

    # The stage running now -------------------------------------------------------------

    def _enter(self, stage: str) -> None:
        if self._stages:
            self._metrics.compute_stage.labels(self._stages[-1]).set(0)
        self._stages.append(stage)
        self._metrics.compute_stage.labels(stage).set(1)

    def _leave(self, stage: str) -> None:
        if stage in self._stages:
            while self._stages and self._stages.pop() != stage:
                pass
        for known in STAGES:
            self._metrics.compute_stage.labels(known).set(0)
        current = self._stages[-1] if self._stages else None
        if current == "start":
            current = "iteration"
        if current is not None:
            self._metrics.compute_stage.labels(current).set(1)
