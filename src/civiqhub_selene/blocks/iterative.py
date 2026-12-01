# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Base class of the estimators that run an iterative algorithm.

:class:`IterativeEstimator` knows how to run an iterative algorithm: several starts,
one seed per start, convergence, and the choice of the best start. A concrete
estimator writes three hooks and never writes a loop nor draws a seed::

    _start(data, rng)                           -> a starting state
    _step(data, state)                          -> the state after one full iteration
    _finish(data, state, history, computation)  -> the public value

A run can be watched with :func:`civiqhub_selene.observe.observing`: each start, its
initialization, each iteration and the finish send an event, with the sizes a concrete
estimator gives in :meth:`IterativeEstimator._facts` and the costs it documents in
``complexity``.
"""

import math
import time
from abc import abstractmethod
from collections.abc import Callable, Mapping
from typing import ClassVar, Generic, Protocol, TypeVar, final

import numpy as np

from civiqhub_selene.blocks._numerics import History, iterate
from civiqhub_selene.errors import EstimatorDefinitionError
from civiqhub_selene.estimator import DataT_contra, Estimator, ValueT_co
from civiqhub_selene.observe import Event, Fact, emit, is_observed, stage

__all__ = ["HasObjective", "IterativeEstimator"]


class HasObjective(Protocol):
    """Any state that carries the quantity its algorithm maximises."""

    @property
    def objective(self) -> float:
        """The quantity the algorithm maximises, at this state."""
        ...


StateT = TypeVar("StateT", bound=HasObjective)


def _comparable(objective: float) -> float:
    """Read an objective for a comparison: a value that is not a number never wins."""
    value = float(objective)
    return -math.inf if math.isnan(value) else value


class IterativeEstimator(
    Estimator[DataT_contra, ValueT_co], Generic[DataT_contra, StateT, ValueT_co]
):
    """An estimator that maximises an objective from several random starts.

    ``_compute`` is written once, here: it derives one seed per start from the seed
    received, runs every start to convergence with ``iterate``, the only convergence
    loop of the package, keeps the start whose final objective is the largest (the
    first one on a tie) and hands it to :meth:`_finish`.

    A step must not lower the objective. A start stops as soon as its gain of
    objective goes under ``tolerance``, or after ``max_iterations`` steps.

    See the mathematical model: :doc:`/model/estimation`.

    Fields a concrete subclass declares:

    Attributes:
        n_starts: Number of random starts; the best one is kept.
        max_iterations: Largest number of iterations of a start.
        tolerance: Gain of objective under which a start stops.

    Class attribute a concrete subclass may declare:

    Attributes:
        complexity: The cost of one call of each hook, keyed by stage
            (``initialization``, ``iteration``, ``finish``), in the letters of
            :data:`civiqhub_selene.observe.SYMBOLS`. The events of a watched run carry it.
    """

    stochastic: ClassVar[bool] = True
    dependencies: ClassVar[tuple[str, ...]] = ("numpy",)
    complexity: ClassVar[Mapping[str, str]] = {}

    n_starts: int
    max_iterations: int
    tolerance: float

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if "_compute" in cls.__dict__:
            raise EstimatorDefinitionError(
                f"{cls.__name__} redefines _compute(), which is written once in IterativeEstimator",
                hint="Write the algorithm in _start(), _step() and _finish().",
            )

    @final
    def _compute(self, data: DataT_contra, *, seed: int, computation: str) -> ValueT_co:
        observed = is_observed()
        cls = type(self)
        where = f"{cls.__module__}.{cls.__qualname__}"
        costs = cls.complexity
        if observed:
            method = cls.method()
            emit(
                Event(
                    "run_started",
                    "run",
                    f"{where}._compute",
                    facts={
                        "method": method.name,
                        "version": method.version,
                        "n_starts": int(self.n_starts),
                        "max_iterations": int(self.max_iterations),
                        "tolerance": float(self.tolerance),
                        **self._facts(data),
                    },
                )
            )
        began = time.perf_counter()
        best: tuple[int, StateT, History] | None = None
        total_iterations = 0
        for index, start_seed in enumerate(np.random.SeedSequence(seed).spawn(self.n_starts)):
            with stage("start", f"{where}._compute", start=index) as start_facts:
                rng = np.random.default_rng(start_seed)
                with stage(
                    "initialization",
                    f"{where}._start",
                    complexity=costs.get("initialization"),
                    start=index,
                ):
                    first = self._start(data, rng)
                state, history = iterate(
                    (
                        self._timed_step(data, index, f"{where}._step", costs.get("iteration"))
                        if observed
                        else lambda current: self._step(data, current)
                    ),
                    first,
                    gap=lambda old, new: float(new.objective) - float(old.objective),
                    value=lambda current: float(current.objective),
                    tolerance=self.tolerance,
                    max_iterations=self.max_iterations,
                )
                total_iterations += history.n_iterations
                start_facts.update(
                    n_iterations=history.n_iterations,
                    converged=history.converged,
                    objective=float(state.objective),
                )
            if best is None or _comparable(state.objective) > _comparable(best[1].objective):
                best = (index, state, history)
        assert best is not None, "n_starts is at least 1"
        kept, state, history = best
        with stage("finish", f"{where}._finish", complexity=costs.get("finish")):
            value = self._finish(data, state, history, computation)
        if observed:
            emit(
                Event(
                    "run_ended",
                    "run",
                    f"{where}._compute",
                    elapsed_seconds=time.perf_counter() - began,
                    facts={
                        "kept_start": kept,
                        "n_iterations": total_iterations,
                        "converged": history.converged,
                        "objective": float(state.objective),
                    },
                )
            )
        return value

    def _timed_step(
        self, data: DataT_contra, start: int, function: str, complexity: str | None
    ) -> Callable[[StateT], StateT]:
        """Return ``_step`` on ``data``, sending one ``iteration`` event after each call."""
        count = 0

        def step(current: StateT) -> StateT:
            nonlocal count
            began = time.perf_counter()
            new = self._step(data, current)
            elapsed = time.perf_counter() - began
            count += 1
            emit(
                Event(
                    "iteration",
                    "iteration",
                    function,
                    complexity,
                    start,
                    count,
                    elapsed,
                    {
                        "objective": float(new.objective),
                        "gain": float(new.objective) - float(current.objective),
                    },
                )
            )
            return new

        return step

    def _facts(self, data: DataT_contra) -> Mapping[str, Fact]:
        """Return the sizes and settings a watched run reports: numbers, names and flags.

        Called only when an observer is installed. Never a vote, an identifier or a
        membership.
        """
        return {}

    @abstractmethod
    def _start(self, data: DataT_contra, rng: np.random.Generator) -> StateT:
        """Return a starting state. Called once per start, with the generator of the start."""

    @abstractmethod
    def _step(self, data: DataT_contra, state: StateT) -> StateT:
        """Return the state after one full iteration. It must not lower ``objective``."""

    @abstractmethod
    def _finish(
        self, data: DataT_contra, state: StateT, history: History, computation: str
    ) -> ValueT_co:
        """Return the public value drawn from the best final state.

        Args:
            data: The input.
            state: The final state of the start that was kept.
            history: The objective after each iteration of that start, and whether it
                converged.
            computation: Fingerprint the result will carry.
        """
