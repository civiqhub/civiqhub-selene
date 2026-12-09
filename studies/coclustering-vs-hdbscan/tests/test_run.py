# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

import csv
import json
from pathlib import Path

from selene_compare.run import main


def test_the_quick_grid_writes_scores_and_no_label(tmp_path: Path) -> None:
    main(["--quick", "--out", str(tmp_path)])
    with (tmp_path / "runs.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["method"] for row in rows} == {"block_model", "hdbscan"}
    assert not any("label" in column for column in rows[0])
    assert (tmp_path / "summary.md").read_text(encoding="utf-8").startswith("| Voters")
    versions = json.loads((tmp_path / "versions.json").read_text(encoding="utf-8"))
    assert versions["grid"] == "quick"
    assert versions["primary_hdbscan"] == "pca3/15/single"


def test_the_grid_is_deterministic(tmp_path: Path) -> None:
    main(["--quick", "--out", str(tmp_path / "a")])
    main(["--quick", "--out", str(tmp_path / "b")])
    first = (tmp_path / "a" / "runs.csv").read_text(encoding="utf-8")
    assert first == (tmp_path / "b" / "runs.csv").read_text(encoding="utf-8")


def test_the_summary_can_be_rebuilt_from_the_csv(tmp_path: Path) -> None:
    main(["--quick", "--out", str(tmp_path)])
    written = (tmp_path / "summary.md").read_text(encoding="utf-8")
    main(["--summarise", str(tmp_path)])
    assert (tmp_path / "summary.md").read_text(encoding="utf-8") == written
