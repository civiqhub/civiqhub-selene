# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Deviation 1 of PROTOCOL.md: measure P1 on the stream of E3a again, with the instrument
that counts a member without cells at its arrival.

    python scripts/remeasure_p1.py --raw /path/to/raw --workers 2

Reads the E3a jobs of ``--raw`` and writes ``E3a/P1_remeasured.json`` there, which
``scripts/report.py`` reads next to the first measure.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from selene_stream.experiments import remeasure_p1


def _one(job: Path) -> dict[str, Any]:
    spec = json.loads((job / "job.json").read_text())
    record = remeasure_p1(int(spec["seed"]), float(spec["beta"]), job / "exact.json")
    print(f"{job.name}: {record['decreases']} decreases, gap {record['trajectory_gap']:.1e}")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    arguments = parser.parse_args()
    jobs = sorted(path.parent for path in (arguments.raw / "E3a").glob("*/job.json"))
    with ProcessPoolExecutor(arguments.workers) as pool:
        records = list(pool.map(_one, jobs))
    target = arguments.raw / "E3a" / "P1_remeasured.json"
    target.write_text(json.dumps(records, indent=1) + "\n")
    print(f"wrote {target}: {sum(r['decreases'] for r in records)} decreases in all")


if __name__ == "__main__":
    main()
