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
    "compare_settings",
    "describe_pipeline",
    "get_item",
    "get_verdicts",
    "list_datasets",
    "place_histograms",
    "sweep_setting",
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
    "(certainty below certainty_threshold): more votes are needed before calling it.",
    "waiting": "Fewer votes than min_votes, or no vote: nothing is called yet.",
}

CALL_ORDER = ("adopt", "reject", "debate", "indifferent", "uncertain", "waiting")
"""The order in which answers count the calls: decided first, then what is not called."""

MAX_CONFIGURATIONS = 12
MAX_SWEEP_VALUES = 21
MAX_WORK = 500_000
"""Items x posterior draws over the runs of one comparison or sweep, about half a minute."""

SWEEP_GRIDS: dict[str, tuple[float | int, ...]] = {
    "debate_threshold": (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7),
    "neutral_band": (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4),
    "certainty_threshold": (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
    "min_votes": (0, 5, 10, 20, 30, 50, 100),
}
"""The values a sweep tries when the agent gives none."""

CHOOSING_SETTINGS = (
    "To propose settings, do not guess: call sweep_setting to see how the number of items "
    "to adopt, reject and debate moves with one setting, then compare_settings to check two "
    "to twelve full configurations side by side, and give the user the counts of each "
    "configuration with the items that change. debate_threshold moves items between debate "
    "and a side; neutral_band between a side and indifferent; certainty_threshold between "
    "a verdict and uncertain; min_votes between a verdict and waiting."
)
if set(CALL_ORDER) != set(CALLS):
    raise RuntimeError("the engine changed its calls")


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
        "debate_threshold": {
            "value": _round(debate),
            "reads": f"debate while debate_threshold <= {_round(debate)}"
            if entry.verdict == "debate"
            else f"would become debate if debate_threshold <= {_round(debate)}",
        },
        "certainty_threshold": {
            "value": _round(entry.certainty),
            "reads": f"shown while certainty_threshold <= {_round(entry.certainty)}",
        },
        "min_votes": {"value": entry.votes, "reads": f"waiting if min_votes > {entry.votes}"},
    }
    if entry.verdict != "debate":
        points["neutral_band"] = {
            "value": _round(side),
            "reads": f"indifferent while neutral_band > {_round(side)}"
            if entry.verdict == "indifferent"
            else f"would become indifferent if neutral_band > {_round(side)}",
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
    result = settings.estimator(kept_samples).estimate(
        dataset.histograms(), seed=settings.random_seed
    )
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
        "choosing_settings": CHOOSING_SETTINGS,
        "privacy": "Aggregates only: the server reads counts per level and never a voter, a "
        "ballot or a group membership. It writes nothing.",
        "tools": {
            "list_datasets": "datasets available on this server",
            "get_verdicts": "verdict, position and certainty of every item, filtered",
            "get_item": "one item with its counts, posterior samples and tipping points",
            "place_histograms": "verdicts of counts the agent provides",
            "sweep_setting": "how many items each call gets as one setting varies",
            "compare_settings": "counts per call and changed items of 1 to "
            f"{MAX_CONFIGURATIONS} configurations side by side",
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
    tally = {call: 0 for call in CALL_ORDER}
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


def _tally(entries: Sequence[Any]) -> dict[str, int]:
    tally = {call: 0 for call in CALL_ORDER}
    for entry in entries:
        tally[entry.call] += 1
    return tally


def _reads(tally: Mapping[str, int]) -> str:
    return ", ".join(f"{tally[call]} {call}" for call in CALL_ORDER)


def _check_work(dataset: Dataset, runs: Sequence[VerdictSettings]) -> None:
    work = sum(len(dataset.items) * settings.posterior_draws for settings in runs)
    if work > MAX_WORK:
        raise ToolError(
            f"this comparison asks for {work} draws (items x posterior_draws x configurations), "
            f"more than {MAX_WORK}: lower posterior_draws or compare fewer configurations"
        )


def compare_settings(
    datasets: Mapping[str, Dataset],
    dataset: str,
    configurations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Counts per call, items per call and changed items of several configurations.

    Each configuration is ``{label?, <setting>?...}``; a missing setting keeps the engine
    default, so ``{}`` is the default configuration. Items that change are listed against
    the first configuration.
    """
    chosen = _dataset_of(datasets, dataset)
    if (
        not isinstance(configurations, Sequence)
        or not 1 <= len(configurations) <= MAX_CONFIGURATIONS
    ):
        raise ToolError(f"configurations is a list of 1 to {MAX_CONFIGURATIONS} objects")
    runs: list[tuple[str, VerdictSettings]] = []
    for position, raw in enumerate(configurations):
        if not isinstance(raw, Mapping):
            raise ToolError(f"configurations[{position}]: an object")
        given = dict(raw)
        label = given.pop("label", None) or (
            "engine defaults"
            if not any(v is not None for v in given.values())
            else f"configuration {position + 1}"
        )
        if not isinstance(label, str):
            raise ToolError(f"configurations[{position}].label: text")
        try:
            runs.append((label, VerdictSettings.from_call(**given)))
        except (TypeError, ValueError) as error:
            raise ToolError(f"configurations[{position}]: {error}") from None
    _check_work(chosen, [settings for _, settings in runs])
    first: list[Any] | None = None
    results = []
    for label, settings in runs:
        entries = _run(chosen, settings, kept_samples=0)
        tally = _tally(entries)
        changed = []
        if first is not None:
            for item, before, after in zip(chosen.items, first, entries, strict=True):
                if before.call != after.call:
                    changed.append(
                        {"id": item.id, "label": item.label, "from": before.call, "to": after.call}
                    )
        else:
            first = entries
        results.append(
            {
                "label": label,
                "settings": settings.as_dict(),
                "counts": tally,
                "reads": f"{label}: {_reads(tally)}",
                "items_by_call": {
                    call: [
                        item.id
                        for item, entry in zip(chosen.items, entries, strict=True)
                        if entry.call == call
                    ]
                    for call in CALL_ORDER
                },
                "changed_from_first": changed,
            }
        )
    return {
        "dataset": {"id": chosen.id, "title": chosen.title, "fingerprint": chosen.fingerprint()},
        "engine": _engine(),
        "items": len(chosen.items),
        "configurations": results,
    }


def sweep_setting(
    datasets: Mapping[str, Dataset],
    dataset: str,
    setting: str,
    values: Sequence[float | int] | None = None,
    **base: Any,
) -> dict[str, Any]:
    """How many items each call gets as one setting takes several values, the others fixed."""
    if setting not in SWEEP_GRIDS:
        raise ToolError(f"setting is one of {sorted(SWEEP_GRIDS)}, got {setting!r}")
    tried = list(SWEEP_GRIDS[setting] if values is None else values)
    if not 1 <= len(tried) <= MAX_SWEEP_VALUES:
        raise ToolError(f"values is a list of 1 to {MAX_SWEEP_VALUES} numbers")
    fixed = {name: value for name, value in base.items() if value is not None}
    fixed.pop(setting, None)
    try:
        runs = [VerdictSettings.from_call(**fixed, **{setting: value}) for value in tried]
    except (TypeError, ValueError) as error:
        raise ToolError(str(error)) from None
    chosen = _dataset_of(datasets, dataset)
    _check_work(chosen, runs)
    rows = []
    for value, settings in zip(tried, runs, strict=True):
        tally = _tally(_run(chosen, settings, kept_samples=0))
        rows.append(
            {"value": value, "counts": tally, "reads": f"{setting} = {value}: {_reads(tally)}"}
        )
    others = runs[0].as_dict()
    others.pop(setting)
    return {
        "dataset": {"id": chosen.id, "title": chosen.title, "fingerprint": chosen.fingerprint()},
        "engine": _engine(),
        "setting": setting,
        "meaning": SETTING_DOCS[setting]["meaning"],
        "effect": SETTING_DOCS[setting]["effect"],
        "other_settings": others,
        "items": len(chosen.items),
        "rows": rows,
    }
