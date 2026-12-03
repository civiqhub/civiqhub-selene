# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The triangle of verdicts: where the votes on one item stand. Standard library only.

Each item gets three weights that sum to one: *reject*, *debate* and *adopt*. They come
from the Leik dispersion of its vote counts, averaged over the four thresholds of the
scale, then straightened so that every point of the triangle can be reached. A rule of
two thresholds reads a verdict from the weights; the posterior of the counts says how
sure that verdict is.

The weights of an item are exact fractions. The posterior draws are floats, from a
generator seeded by the seed of the computation and the name of the item.
"""

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import ClassVar, Generic, TypeVar

from civiqhub_selene.errors import InvalidInputError, InvalidParameterError
from civiqhub_selene.estimator import Estimator
from civiqhub_selene.ordinal.counts import SCORES, VoteCounts
from civiqhub_selene.types import Displayable, Unavailable, UnavailableReason, _fingerprint

__all__ = [
    "INDETERMINATE",
    "VERDICTS",
    "Histograms",
    "ItemVerdict",
    "TriangleVerdicts",
    "VerdictRule",
    "VerdictTriangle",
    "VerdictWeights",
    "leik_dispersion",
    "leik_weights",
    "mean_position",
    "place",
    "posterior_weights",
    "straighten",
]

VERDICTS = ("debate", "adopt", "reject", "indifferent")
"""The four verdicts a rule reads from the weights of one item."""

INDETERMINATE = ("uncertain", "waiting")
"""The two calls that are not a verdict: too unsure, or too few votes."""

NumberT = TypeVar("NumberT", Fraction, float)

_THRESHOLDS = len(SCORES) - 1

# The reachable region of the Leik triangle at five levels is the fan around the top of
# the debate axis, (t, d) = (1/2, 1), over the chain of the four unanimities between the
# notches and the five splits between two adjacent levels. Straightening sends each fan
# triangle onto the triangle that has the same top and the matching stretch of the
# consensus edge: unanimities keep their position, the outer splits go to the corners.
_TOP = (Fraction(1, 2), Fraction(1))
_CHAIN = tuple((Fraction(k, 8), Fraction(1, 4) if k % 2 else Fraction(0)) for k in range(1, 8))
_EDGE = tuple(
    (Fraction(t), Fraction(0))
    for t in (0, Fraction(1, 4), Fraction(3, 8), Fraction(1, 2), Fraction(5, 8), Fraction(3, 4), 1)
)


@dataclass(frozen=True)
class VerdictWeights(Generic[NumberT]):
    """Three weights that sum to one: the position of an item in the triangle.

    Attributes:
        reject: Weight of the consensus against the item.
        debate: Weight of the dissensus, the Leik dispersion before straightening.
        adopt: Weight of the consensus for the item.
    """

    reject: NumberT
    debate: NumberT
    adopt: NumberT

    @property
    def polarity(self) -> NumberT:
        """``adopt - reject``, from -1 (everyone against) to +1 (everyone for)."""
        return self.adopt - self.reject

    def as_tuple(self) -> tuple[NumberT, NumberT, NumberT]:
        """The weights in the order reject, debate, adopt."""
        return (self.reject, self.debate, self.adopt)


def _above(cumulative: Sequence[NumberT]) -> list[NumberT]:
    return [1 - share for share in cumulative]


def _check_votes(votes: VoteCounts) -> VoteCounts:
    if not isinstance(votes, VoteCounts):
        raise InvalidInputError(f"the triangle reads VoteCounts, got {type(votes).__name__}")
    return votes


def mean_position(votes: VoteCounts) -> Fraction:
    """The mean level of the votes, scaled to [0, 1]: 0 if all at -2, 1 if all at +2.

    With ``a[c] = 1 - f_le[c]`` the share of the votes above the threshold ``c``::

        t = (a[1] + a[2] + a[3] + a[4]) / 4

    Raises:
        InvalidInputError: If there is no vote.
    """
    above = _above(_check_votes(votes).cumulative_shares)
    return sum(above, Fraction(0)) / _THRESHOLDS


def leik_dispersion(votes: VoteCounts) -> Fraction:
    """Leik's ordinal dispersion, from 0 (a unanimity) to 1 (two equal opposite camps)::

        d = (2 min(a[1], 1 - a[1]) + ... + 2 min(a[4], 1 - a[4])) / 4

    Raises:
        InvalidInputError: If there is no vote.
    """
    above = _above(_check_votes(votes).cumulative_shares)
    return sum((2 * min(a, 1 - a) for a in above), Fraction(0)) / _THRESHOLDS


def _leik(above: Sequence[NumberT]) -> VerdictWeights[NumberT]:
    zero = above[0] - above[0]
    debate, adopt, reject = zero, zero, zero
    for a in above:
        debate += 2 * min(a, 1 - a)
        if 2 * a > 1:
            adopt += 2 * a - 1
        else:
            reject += 1 - 2 * a
    return VerdictWeights(reject / _THRESHOLDS, debate / _THRESHOLDS, adopt / _THRESHOLDS)


def leik_weights(votes: VoteCounts) -> VerdictWeights[Fraction]:
    """The weights before straightening: each threshold splits its votes between debate
    and the camp of its majority, and the four thresholds are averaged.

    At each threshold, ``2 min(a, 1 - a)`` goes to debate and ``|2a - 1|`` to adopt if
    ``a > 1/2``, to reject otherwise. Then ``debate`` is
    :func:`~civiqhub_selene.ordinal.verdicts.leik_dispersion` and ``adopt - reject = 2 t - 1``,
    with ``t`` the :func:`~civiqhub_selene.ordinal.verdicts.mean_position`.

    Raises:
        InvalidInputError: If there is no vote.
    """
    return _leik(_above(_check_votes(votes).cumulative_shares))


def _barycentric(
    point: tuple[NumberT, NumberT],
    a: tuple[Fraction, Fraction],
    b: tuple[Fraction, Fraction],
    c: tuple[Fraction, Fraction],
) -> tuple[NumberT, NumberT, NumberT]:
    (x, y), (ax, ay), (bx, by), (cx, cy) = point, a, b, c
    det = (ax - cx) * (by - cy) - (bx - cx) * (ay - cy)
    first = ((x - cx) * (by - cy) - (bx - cx) * (y - cy)) / det
    second = ((ax - cx) * (y - cy) - (x - cx) * (ay - cy)) / det
    return (first, second, 1 - first - second)


def straighten(weights: VerdictWeights[NumberT]) -> VerdictWeights[NumberT]:
    """Map the reachable part of the Leik triangle onto the whole triangle.

    At five levels the Leik weights never reach the four notches of the consensus edge
    between two adjacent unanimities. This map is affine on each of the six triangles
    of a fan around the top of the debate axis, continuous, and one to one between the
    reachable region and the triangle: it keeps the order of the polarity and the order
    of the debate weight along each ray from the top, keeps each unanimity at its place
    on the consensus edge, and sends the outer splits (half at -2, half at -1; half at
    +1, half at +2) to the corners. Exact fractions stay exact.

    Raises:
        InvalidInputError: If the weights do not sum to one.
    """
    total = weights.reject + weights.debate + weights.adopt
    if abs(total - 1) > 1e-9:
        raise InvalidInputError(f"the weights of a point sum to one, got {total}")
    point = ((1 + weights.polarity) / 2, weights.debate)
    best: tuple[int, tuple[NumberT, NumberT, NumberT]] | None = None
    for index in range(len(_CHAIN) - 1):
        lam = _barycentric(point, _TOP, _CHAIN[index], _CHAIN[index + 1])
        if best is None or min(lam) > min(best[1]):
            best = (index, lam)
    assert best is not None
    index, (top, left, right) = best
    if min(top, left, right) < 0:
        top, left, right = (max(x, 0 * x) for x in (top, left, right))
        scale = top + left + right
        top, left, right = top / scale, left / scale, right / scale
    position = left * _EDGE[index][0] + right * _EDGE[index + 1][0] + top * _TOP[0]
    debate = top
    polarity = 2 * position - 1
    return VerdictWeights((1 - debate - polarity) / 2, debate, (1 - debate + polarity) / 2)


def place(votes: VoteCounts) -> VerdictWeights[Fraction]:
    """The position of an item: the straightened Leik weights.

    That is :func:`~civiqhub_selene.ordinal.verdicts.straighten` of
    :func:`~civiqhub_selene.ordinal.verdicts.leik_weights`.

    Raises:
        InvalidInputError: If there is no vote.
    """
    return straighten(leik_weights(votes))


def posterior_weights(
    votes: VoteCounts, draws: int, generator: random.Random
) -> list[VerdictWeights[float]]:
    """Positions drawn from the posterior of the shares, Dirichlet(N + 1/2).

    Jeffreys' prior keeps every level possible, so an item without a vote at some
    level can still move. The draws are floats; the generator is the caller's.

    Raises:
        InvalidParameterError: If ``draws`` is not a positive integer.
    """
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise InvalidParameterError(f"draws is a positive integer, got {draws!r}")
    alphas = [count + 0.5 for count in _check_votes(votes).counts]
    positions = []
    for _ in range(draws):
        gammas = [generator.gammavariate(alpha, 1.0) for alpha in alphas]
        total = sum(gammas)
        running, cumulative = 0.0, []
        for gamma in gammas[:-1]:
            running += gamma / total
            cumulative.append(min(running, 1.0))
        positions.append(straighten(_leik(_above(cumulative))))
    return positions


def _probability(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise InvalidParameterError(f"{name} is a number from 0 to 1, got {value!r}")
    return float(value)


@dataclass(frozen=True, kw_only=True)
class VerdictRule:
    """How a group reads a verdict from a position.

    An item is *debate* when its debate weight reaches ``debate_threshold``. Otherwise
    its polarity decides: *indifferent* within the neutral band, *adopt* above it,
    *reject* below it.

    Attributes:
        debate_threshold: The debate weight from which an item is debated, τ.
        neutral_band: Half-width of the band of polarity read as indifference, δ.
    """

    debate_threshold: float = 0.40
    neutral_band: float = 0.15

    def __post_init__(self) -> None:
        _probability("debate_threshold", self.debate_threshold)
        _probability("neutral_band", self.neutral_band)

    def classify(self, weights: VerdictWeights[Fraction] | VerdictWeights[float]) -> str:
        """Return the verdict of one position, one of :data:`VERDICTS`."""
        if weights.debate >= self.debate_threshold:
            return "debate"
        polarity = weights.polarity
        if -self.neutral_band < polarity < self.neutral_band:
            return "indifferent"
        return "adopt" if polarity > 0 else "reject"


@dataclass(frozen=True)
class Histograms:
    """The vote counts of the items of one dataset, each named by an opaque identifier.

    Attributes:
        items: One :class:`~civiqhub_selene.ordinal.VoteCounts` per item; its ``name``
            is the identifier of the item and is unique.

    Raises:
        InvalidInputError: If an item is not ``VoteCounts`` or two items share a name.
    """

    items: tuple[VoteCounts, ...]
    lineage: tuple[str, ...] = field(default=(), compare=False)

    def __init__(self, items: Iterable[VoteCounts], lineage: Iterable[str] = ()) -> None:
        received = tuple(items)
        names = set()
        for votes in received:
            if not isinstance(votes, VoteCounts):
                raise InvalidInputError(
                    f"the items of histograms are VoteCounts, got {type(votes).__name__}"
                )
            if votes.name in names:
                raise InvalidInputError(f"two items are named {votes.name!r}")
            names.add(votes.name)
        object.__setattr__(self, "items", received)
        object.__setattr__(self, "lineage", tuple(lineage))

    def fingerprint(self) -> str:
        """A stable fingerprint of the counts and names, whatever the order of the items."""
        return _fingerprint(
            ["Histograms", sorted([votes.name, list(votes.counts)] for votes in self.items)]
        )


@dataclass(frozen=True)
class ItemVerdict:
    """The place and the verdict of one item.

    Attributes:
        name: The identifier of the item.
        votes: The number of votes.
        weights: The position, exact; ``None`` without a vote.
        verdict: The verdict of the position under the rule, ``None`` without a vote.
        certainty: The share of the posterior draws that give the same verdict.
        probabilities: The share of the posterior draws per verdict, the four keys of
            :data:`~civiqhub_selene.ordinal.verdicts.VERDICTS`.
        call: What to show: the verdict when it is sure enough, ``"uncertain"`` when it
            is not, ``"waiting"`` when the item has fewer votes than required.
        samples: A few posterior positions, rounded, for the display of the spread.
    """

    name: str
    votes: int
    weights: VerdictWeights[Fraction] | None
    verdict: str | None
    certainty: float
    probabilities: tuple[tuple[str, float], ...]
    call: str
    samples: tuple[VerdictWeights[float], ...]


@dataclass(frozen=True, repr=False)
class TriangleVerdicts(Displayable):
    """The verdicts of every item of a dataset, in the order of the input."""

    items: tuple[ItemVerdict, ...]

    def counts(self) -> dict[str, int]:
        """How many items get each call."""
        tally = {call: 0 for call in (*VERDICTS, *INDETERMINATE)}
        for item in self.items:
            tally[item.call] += 1
        return tally

    def _describe(self) -> list[str]:
        tally = ", ".join(f"{call} {count}" for call, count in self.counts().items() if count)
        return [f"TriangleVerdicts({len(self.items)} items: {tally})"]


@dataclass(frozen=True, kw_only=True)
class VerdictTriangle(Estimator[Histograms, TriangleVerdicts]):
    """Place every item in the triangle of verdicts and say how sure each verdict is.

    The position is :func:`~civiqhub_selene.ordinal.verdicts.place`. The certainty is the share of
    ``draws`` positions of the posterior
    (:func:`~civiqhub_selene.ordinal.verdicts.posterior_weights`) that get the verdict of the
    position; the generator of an item is seeded by the seed and the name of the item, so the result
    does not depend on the order of the items.

    Attributes:
        rule: The thresholds of the verdict.
        certainty: The certainty from which a verdict is called rather than uncertain.
        min_votes: The number of votes below which an item is waiting.
        draws: The number of posterior positions behind the certainty.
        kept_samples: How many of them each item returns, rounded to three decimals.
    """

    name: ClassVar[str] = "verdict_triangle"
    version: ClassVar[str] = "0.1.0"
    reference: ClassVar[str] = (
        "Leik, R. K. (1966). A measure of ordinal consensus. "
        "Pacific Sociological Review, 9(2), 85-90."
    )
    input_type: ClassVar[type] = Histograms
    stochastic: ClassVar[bool] = True
    generator: ClassVar[str] = "random.Random"

    rule: VerdictRule = field(default_factory=VerdictRule)
    certainty: float = 0.80
    min_votes: int = 0
    draws: int = 400
    kept_samples: int = 48

    def __post_init__(self) -> None:
        if not isinstance(self.rule, VerdictRule):
            raise InvalidParameterError(f"rule is a VerdictRule, got {self.rule!r}")
        _probability("certainty", self.certainty)
        for name in ("min_votes", "draws", "kept_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise InvalidParameterError(f"{name} is a non-negative integer, got {value!r}")
        if self.draws < 1:
            raise InvalidParameterError(f"draws is a positive integer, got {self.draws!r}")
        if self.kept_samples > self.draws:
            raise InvalidParameterError(
                f"kept_samples ({self.kept_samples}) cannot exceed draws ({self.draws})"
            )

    def _why_unavailable(self, data: Histograms) -> Unavailable | None:
        if not data.items:
            return Unavailable(UnavailableReason.NO_VOTES, "There is no item to place.")
        return None

    def _item(self, votes: VoteCounts, seed: int) -> ItemVerdict:
        empty = tuple((verdict, 0.0) for verdict in VERDICTS)
        if votes.total == 0:
            return ItemVerdict(votes.name, 0, None, None, 0.0, empty, "waiting", ())
        weights = place(votes)
        verdict = self.rule.classify(weights)
        generator = random.Random(f"{seed}:{votes.name}")
        drawn = posterior_weights(votes, self.draws, generator)
        calls = [self.rule.classify(position) for position in drawn]
        probabilities = tuple((v, calls.count(v) / self.draws) for v in VERDICTS)
        certainty = calls.count(verdict) / self.draws
        if votes.total < self.min_votes:
            call = "waiting"
        elif certainty >= self.certainty:
            call = verdict
        else:
            call = "uncertain"
        samples = tuple(
            VerdictWeights(*(round(x, 3) for x in position.as_tuple()))
            for position in drawn[: self.kept_samples]
        )
        return ItemVerdict(
            votes.name, votes.total, weights, verdict, certainty, probabilities, call, samples
        )

    def _compute(self, data: Histograms, *, seed: int, computation: str) -> TriangleVerdicts:
        return TriangleVerdicts(tuple(self._item(votes, seed) for votes in data.items))
