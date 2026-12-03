# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The server holds aggregates only: anything that could name a voter is refused."""

import json
from pathlib import Path
from typing import Any

import pytest

from selene_mcp import tools
from selene_mcp.datasets import DatasetError, load_datasets, parse_csv, parse_json

ITEM_FIELDS = {"id", "label", "votes", "call", "verdict", "certainty", "position", "probabilities"}


def _document(**extra_item: Any) -> str:
    return json.dumps(
        {
            "schema": "selene-mcp.dataset/1",
            "id": "d",
            "items": [{"id": "p1", "counts": [1, 2, 3], **extra_item}],
        }
    )


@pytest.mark.parametrize("field", ["voters", "ballots", "group_memberships", "user_id"])
def test_a_dataset_with_individual_data_is_refused(field: str) -> None:
    with pytest.raises(DatasetError, match="counts only"):
        parse_json(_document(**{field: ["alice"]}), "d.json")


def test_unknown_dataset_fields_are_refused() -> None:
    document = json.loads(_document())
    document["voters"] = []
    with pytest.raises(DatasetError, match="aggregates only"):
        parse_json(json.dumps(document), "d.json")


@pytest.mark.parametrize("field", ["voter", "ballots"])
def test_inline_counts_with_individual_data_are_refused(field: str) -> None:
    with pytest.raises(tools.ToolError, match="never a voter"):
        tools.place_histograms([{"id": "a", "counts": [1, 2], field: "x"}])


def test_answers_carry_only_aggregate_fields() -> None:
    answer = tools.get_verdicts(load_datasets(None), "synthetic-city-budget")
    for item in answer["items"]:
        assert set(item) == ITEM_FIELDS


def test_csv_reads_counts_and_refuses_text_counts() -> None:
    dataset = parse_csv("id,label,l1,l2,l3\np1,One,1,2,3\n", "budget", "budget.csv")
    assert dataset.items[0].counts == (1, 2, 3)
    with pytest.raises(DatasetError, match="integers"):
        parse_csv("id,label,l1,l2\np1,One,alice,2\n", "budget", "budget.csv")


def test_a_data_directory_is_read(tmp_path: Path) -> None:
    (tmp_path / "budget.csv").write_text("id,label,l1,l2,l3\np1,One,1,2,3\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    assert list(load_datasets(tmp_path)) == ["budget"]
