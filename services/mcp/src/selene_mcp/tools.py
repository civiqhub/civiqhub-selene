# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The read-only tools of the server, as plain functions over the loaded datasets.

Every number an answer carries comes from ``civiqhub_selene``: the position and the verdict
from :func:`~civiqhub_selene.ordinal.verdicts.place` and the rule, the certainty from the
posterior draws of :class:`~civiqhub_selene.ordinal.verdicts.VerdictTriangle`. This module
only selects, orders by input and explains which setting would change a call; it does not
define any metric. Every answer repeats the settings, the engine version and the
fingerprint of the data, so that an agent can cite and redo it.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import civiqhub_selene
from civiqhub_selene.ordinal.verdicts import INDETERMINATE, VERDICTS, VerdictTriangle
from selene_mcp import __version__
from selene_mcp.datasets import (
    MAX_LEVELS,
    Dataset,
    DatasetError,
    Item,
    _counts,
    _dataset,
    _identifier,
)
from selene_mcp.settings import SETTING_DOCS, VerdictSettings

__all__ = [
    "CALLS",
    "ToolError",
    "describe_pipeline",
    "get_item",
    "get_verdicts",
    "list_datasets",
    "place_histograms",
]

CALLS = (*VERDICTS, *INDETERMINATE)
MAX_INLINE_ITEMS = 500
_DIGITS = 4

VERDICT_DOCS = {
    "adopt": "Consensus for the item: the group agrees, it can be adopted.",
    "reject": "Consensus against the item: the group disagrees, it can be dropped.",
    "debate": "Dissensus: the group is split, the item needs debate before any decision.",
    "indifferent": "No dissensus and no clear side: the group is mostly neutral.",
    "uncertain": "The position has a verdict, but too few posterior draws agree with it "
    "(certainty below the setting): more votes are needed before calling it.",
    "waiting": "Fewer votes than min_votes, or no vote: nothing is called yet.",
}


class ToolError(ValueError):
    """A call the server refuses, with a message an agent can act on."""


def _round(value: float) -> float:
    return round(float(value), _DIGITS)


def _engine() -> dict[str, Any]:
    method = VerdictTriangle.method()
    return {
        "package": "civiqhub-selene",
        "version": civiqhub_selene.__version__,
        "method": method.name,
        "method_version": method.version,
        "reference": method.reference,
        "server": f"selene-mcp {__version__}",
    }


def _dataset_of(datasets: Mapping[str, Dataset], dataset: str) -> Dataset:
    try:
        return datasets[dataset]
    except KeyError:
        raise ToolError(f"unknown dataset {dataset!r}; known: {sorted(datasets)}") from None


def _settings(given: Mapping[str, Any]) -> VerdictSettings:
    try:
        return VerdictSettings.from_call(**given)
    except ValueError as error:
        raise ToolError(str(error)) from None


def _tipping_points(entry: Any, settings: VerdictSettings) -> dict[str, Any]:
    """Which value of each setting would change the call of one item, all else equal."""
    weights = entry.weights
    if weights is None:
        return {}
    debate = float(weights.debate)
    side = abs(float(weights.polarity))
    points: dict[str, Any] = {
        "tau": {
            "value": _round(debate),
            "reads": f"debate while tau <= {_round(debate)}"
            if entry.verdict == "debate"
            else f"would become debate if tau <= {_round(debate)}",
        },
        "certainty": {
            "value": _round(entry.certainty),
            "reads": f"shown while certainty <= {_round(entry.certainty)}",
        },
        "min_votes": {"value": entry.votes, "reads": f"waiting if min_votes > {entry.votes}"},
    }
    if entry.verdict != "debate":
        points["delta"] = {
            "value": _round(side),
            "reads": f"indifferent while delta > {_round(side)}"
            if entry.verdict == "indifferent"
            else f"would become indifferent if delta > {_round(side)}",
        }
    return points


def _item_view(item: Item, entry: Any, settings: VerdictSettings, detail: bool) -> dict[str, Any]:
    weights = entry.weights
    view: dict[str, Any] = {
        "id": item.id,
        "label": item.label,
        "votes": entry.votes,
        "call": entry.call,
        "verdict": entry.verdict,
        "certainty": _round(entry.certainty),
        "position": None
        if weights is None
        else {
            "reject": _round(weights.reject),
            "debate": _round(weights.debate),
            "adopt": _round(weights.adopt),
            "polarity": _round(weights.polarity),
        },
        "probabilities": {name: _round(share) for name, share in entry.probabilities},
    }
    if detail:
        view["levels"] = len(item.counts)
        view["counts"] = list(item.counts)
        view["tipping_points"] = _tipping_points(entry, settings)
        view["samples"] = [
            {"reject": s.reject, "debate": s.debate, "adopt": s.adopt} for s in entry.samples
        ]
    return view


def _run(dataset: Dataset, settings: VerdictSettings, kept_samples: int) -> list[Any]:
    result = settings.estimator(kept_samples).estimate(dataset.histograms(), seed=settings.seed)
    if not result.is_available:
        raise ToolError(f"no verdict for dataset {dataset.id!r}: {result.outcome}")
    entries = list(result.value.items)
    if [entry.name for entry in entries] != [item.id for item in dataset.items]:
        raise RuntimeError("the engine changed the order of the items")
    return entries


def _envelope(dataset: Dataset, settings: VerdictSettings) -> dict[str, Any]:
    return {
        "dataset": {"id": dataset.id, "title": dataset.title, "fingerprint": dataset.fingerprint()},
        "settings": settings.as_dict(),
        "engine": _engine(),
    }


def describe_pipeline() -> dict[str, Any]:
    """What the server computes, the settings an agent can change, and what it never shows."""
    return {
        "engine": _engine(),
        "what": "Each item is placed in a triangle whose corners are reject, debate and adopt, "
        "from its votes counted per level of an ordered scale (2 to "
        f"{MAX_LEVELS} levels). The debate weight is the Leik ordinal dispersion; the rule "
        "reads a verdict from the position; the certainty is the share of Dirichlet posterior "
        "draws that give the same verdict.",
        "verdicts": {name: VERDICT_DOCS[name] for name in CALLS},
        "settings": SETTING_DOCS,
        "privacy": "Aggregates only: the server reads counts per level and never a voter, a "
        "ballot or a group membership. It writes nothing.",
        "tools": {
            "list_datasets": "datasets available on this server",
            "get_verdicts": "verdict, position and certainty of every item, filtered",
            "get_item": "one item with its counts, posterior samples and tipping points",
            "place_histograms": "verdicts of counts the agent provides",
        },
    }


def list_datasets(datasets: Mapping[str, Dataset]) -> dict[str, Any]:
    """The datasets of the server, with their size, scale and fingerprint."""
    return {"engine": _engine(), "datasets": [dataset.summary() for dataset in datasets.values()]}


def _verdicts(
    dataset: Dataset,
    settings: VerdictSettings,
    calls: Sequence[str] | None,
    min_certainty: float | None,
    limit: int | None,
) -> dict[str, Any]:
    if calls is not None:
        unknown = sorted(set(calls) - set(CALLS))
        if unknown:
            raise ToolError(f"unknown calls {unknown}; calls are {list(CALLS)}")
    if limit is not None and limit < 1:
        raise ToolError("limit is a positive integer")
    entries = _run(dataset, settings, kept_samples=0)
    tally = {call: 0 for call in CALLS}
    views = []
    for item, entry in zip(dataset.items, entries, strict=True):
        tally[entry.call] += 1
        if calls is not None and entry.call not in calls:
            continue
        if min_certainty is not None and entry.certainty < min_certainty:
            continue
        views.append(_item_view(item, entry, settings, detail=False))
    shown = views if limit is None else views[:limit]
    return {
        **_envelope(dataset, settings),
        "counts": tally,
        "matched": len(views),
        "items": shown,
    }


def get_verdicts(
    datasets: Mapping[str, Dataset],
    dataset: str,
    calls: Sequence[str] | None = None,
    min_certainty: float | None = None,
    limit: int | None = None,
    **settings: Any,
) -> dict[str, Any]:
    """The call, verdict, position and certainty of the items of one dataset."""
    return _verdicts(
        _dataset_of(datasets, dataset), _settings(settings), calls, min_certainty, limit
    )


def get_item(
    datasets: Mapping[str, Dataset], dataset: str, item: str, samples: int = 12, **settings: Any
) -> dict[str, Any]:
    """One item: counts, position, certainty, posterior samples and tipping points."""
    chosen = _dataset_of(datasets, dataset)
    try:
        target = chosen.item(item)
    except KeyError:
        raise ToolError(f"unknown item {item!r} in dataset {dataset!r}") from None
    if not 0 <= samples <= 100:
        raise ToolError("samples is between 0 and 100")
    parsed = _settings(settings)
    single = Dataset(chosen.id, chosen.title, chosen.description, chosen.scale, (target,))
    (entry,) = _run(single, parsed, kept_samples=samples)
    return {
        **_envelope(chosen, parsed),
        "scale": list(chosen.scale),
        "item": _item_view(target, entry, parsed, detail=True),
    }


def place_histograms(
    items: Sequence[Mapping[str, Any]],
    calls: Sequence[str] | None = None,
    **settings: Any,
) -> dict[str, Any]:
    """The verdicts of counts the agent provides: ``[{id, label?, counts}]``."""
    if not isinstance(items, Sequence) or not 1 <= len(items) <= MAX_INLINE_ITEMS:
        raise ToolError(f"items is a list of 1 to {MAX_INLINE_ITEMS} items")
    parsed = []
    try:
        for position, raw in enumerate(items):
            where = f"items[{position}]"
            if not isinstance(raw, Mapping):
                raise DatasetError(f"{where}: an object")
            unknown = set(raw) - {"id", "label", "counts"}
            if unknown:
                raise DatasetError(
                    f"{where}: unknown fields {sorted(unknown)}; counts only, never a voter"
                )
            label = raw.get("label", "")
            if not isinstance(label, str):
                raise DatasetError(f"{where}.label: text")
            counts = raw.get("counts")
            if isinstance(counts, tuple):
                counts = list(counts)
            parsed.append(
                Item(_identifier(raw.get("id"), f"{where}.id"), label, _counts(counts, where))
            )
        inline = _dataset("inline", "Counts given in the call", "", (), parsed)
    except DatasetError as error:
        raise ToolError(str(error)) from None
    return _verdicts(inline, _settings(settings), calls, None, None)
