# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Datasets the server reads: aggregates only, the votes of each item counted per level.

A dataset is a JSON file ``selene-mcp.dataset/1`` or a CSV file in the data directory, or
the bundled synthetic example when no directory is configured. A file that carries
anything else than counts per item (a voter, a ballot, an unknown field) is refused: the
server never holds an individual vote.

JSON::

    {"schema": "selene-mcp.dataset/1", "id": "city-budget", "title": "City budget 2027",
     "description": "...", "scale": ["Strongly disagree", ..., "Strongly agree"],
     "items": [{"id": "p1", "label": "Extend library hours", "counts": [3, 5, 8, 20, 14]}]}

CSV, one item per row, the counts from the most opposed to the most favourable level::

    id,label,level_1,level_2,level_3,level_4,level_5
    p1,Extend library hours,3,5,8,20,14
"""

import csv
import io
import json
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from civiqhub_selene.ordinal.verdicts import Histograms, LevelCounts

__all__ = ["DATASET_SCHEMA", "Dataset", "DatasetError", "Item", "load_datasets"]

DATASET_SCHEMA = "selene-mcp.dataset/1"
MAX_ITEMS = 5000
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_LEVELS = 11
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_DATASET_KEYS = {"schema", "id", "title", "description", "scale", "items"}
_ITEM_KEYS = {"id", "label", "counts"}


class DatasetError(ValueError):
    """A dataset file that the server refuses, with the reason."""


@dataclass(frozen=True)
class Item:
    """One item: an opaque identifier, an optional label, and its counts per level."""

    id: str
    label: str
    counts: tuple[int, ...]

    @property
    def votes(self) -> int:
        return sum(self.counts)


@dataclass(frozen=True)
class Dataset:
    """A named set of items, each placed on its own scale."""

    id: str
    title: str
    description: str
    scale: tuple[str, ...]
    items: tuple[Item, ...]

    def histograms(self) -> Histograms:
        """The engine input: one ``LevelCounts`` per item, named by its identifier."""
        return Histograms(LevelCounts(item.counts, name=item.id) for item in self.items)

    def fingerprint(self) -> str:
        """The fingerprint of the counts, computed by the engine."""
        return self.histograms().fingerprint()

    def item(self, item_id: str) -> Item:
        for item in self.items:
            if item.id == item_id:
                return item
        raise KeyError(item_id)

    def summary(self) -> dict[str, Any]:
        levels = sorted({len(item.counts) for item in self.items})
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "items": len(self.items),
            "votes": sum(item.votes for item in self.items),
            "levels": levels,
            "scale": list(self.scale),
            "fingerprint": self.fingerprint(),
        }


def _identifier(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _ID.match(value):
        raise DatasetError(
            f"{where}: an identifier is 1 to 128 letters, digits, '.', '_', ':' or '-'"
        )
    return value


def _counts(value: Any, where: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not 2 <= len(value) <= MAX_LEVELS:
        raise DatasetError(f"{where}: counts is a list of 2 to {MAX_LEVELS} integers")
    for count in value:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise DatasetError(f"{where}: a count is a non-negative integer, got {count!r}")
    return tuple(value)


def _dataset(
    identifier: str, title: str, description: str, scale: Any, items: list[Item]
) -> Dataset:
    if not items:
        raise DatasetError(f"dataset {identifier}: no item")
    if len(items) > MAX_ITEMS:
        raise DatasetError(f"dataset {identifier}: more than {MAX_ITEMS} items")
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise DatasetError(f"dataset {identifier}: item {item.id} repeats")
        seen.add(item.id)
    if scale is None:
        scale = ()
    if not isinstance(scale, (list, tuple)) or not all(isinstance(label, str) for label in scale):
        raise DatasetError(f"dataset {identifier}: scale is a list of level labels")
    return Dataset(identifier, title, description, tuple(scale), tuple(items))


def parse_json(text: str, source: str) -> Dataset:
    """Read a ``selene-mcp.dataset/1`` document."""
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise DatasetError(f"{source}: not JSON ({error.msg})") from None
    if not isinstance(document, dict) or document.get("schema") != DATASET_SCHEMA:
        raise DatasetError(f"{source}: the schema is {DATASET_SCHEMA!r}")
    unknown = set(document) - _DATASET_KEYS
    if unknown:
        raise DatasetError(
            f"{source}: unknown fields {sorted(unknown)}; a dataset holds aggregates only"
        )
    identifier = _identifier(document.get("id"), f"{source}.id")
    raw_items = document.get("items")
    if not isinstance(raw_items, list):
        raise DatasetError(f"{source}.items: a list of items")
    items = []
    for position, raw in enumerate(raw_items):
        where = f"{source}.items[{position}]"
        if not isinstance(raw, dict):
            raise DatasetError(f"{where}: an object")
        unknown = set(raw) - _ITEM_KEYS
        if unknown:
            raise DatasetError(
                f"{where}: unknown fields {sorted(unknown)}; an item holds counts only"
            )
        label = raw.get("label", "")
        if not isinstance(label, str):
            raise DatasetError(f"{where}.label: text")
        items.append(
            Item(
                _identifier(raw.get("id"), f"{where}.id"), label, _counts(raw.get("counts"), where)
            )
        )
    title = document.get("title", identifier)
    description = document.get("description", "")
    if not isinstance(title, str) or not isinstance(description, str):
        raise DatasetError(f"{source}: title and description are text")
    return _dataset(identifier, title, description, document.get("scale"), items)


def parse_csv(text: str, identifier: str, source: str) -> Dataset:
    """Read a CSV of one item per row: ``id,label`` then one count per level."""
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or [cell.strip().lower() for cell in rows[0][:2]] != ["id", "label"]:
        raise DatasetError(f"{source}: the header starts with id,label")
    header = rows[0]
    if not 2 <= len(header) - 2 <= MAX_LEVELS:
        raise DatasetError(f"{source}: 2 to {MAX_LEVELS} count columns")
    items = []
    for number, row in enumerate(rows[1:], start=2):
        if not any(cell.strip() for cell in row):
            continue
        where = f"{source}:{number}"
        if len(row) != len(header):
            raise DatasetError(f"{where}: {len(header)} cells expected")
        try:
            counts = [int(cell) for cell in row[2:]]
        except ValueError:
            raise DatasetError(f"{where}: counts are integers") from None
        items.append(
            Item(_identifier(row[0].strip(), f"{where}.id"), row[1].strip(), _counts(counts, where))
        )
    return _dataset(_identifier(identifier, source), identifier, "", tuple(header[2:]), items)


def _read(path: Path) -> str:
    if path.stat().st_size > MAX_FILE_BYTES:
        raise DatasetError(f"{path.name}: larger than {MAX_FILE_BYTES} bytes")
    return path.read_text(encoding="utf-8")


def bundled_example() -> Dataset:
    """The synthetic example shipped with the server."""
    text = (
        resources.files("selene_mcp")
        .joinpath("examples/synthetic-city-budget.json")
        .read_text("utf-8")
    )
    return parse_json(text, "synthetic-city-budget.json")


def load_datasets(data_dir: Path | None) -> dict[str, Dataset]:
    """Load every ``*.json`` and ``*.csv`` of ``data_dir``, or the bundled example.

    Raises:
        DatasetError: If a file is refused or two datasets share an identifier.
    """
    if data_dir is None:
        example = bundled_example()
        return {example.id: example}
    if not data_dir.is_dir():
        raise DatasetError(f"SELENE_MCP_DATA_DIR is not a directory: {data_dir}")
    datasets: dict[str, Dataset] = {}
    for path in sorted(data_dir.iterdir()):
        if path.suffix == ".json":
            dataset = parse_json(_read(path), path.name)
        elif path.suffix == ".csv":
            dataset = parse_csv(_read(path), path.stem, path.name)
        else:
            continue
        if dataset.id in datasets:
            raise DatasetError(f"two datasets are named {dataset.id}")
        datasets[dataset.id] = dataset
    if not datasets:
        raise DatasetError(f"no *.json or *.csv dataset in {data_dir}")
    return datasets
