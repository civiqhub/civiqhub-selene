# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Added after the freeze, read by no verdict: the TV of P5 weighted by the mass of the
co-clusters, on the jobs of E3a.

    python scripts/p5_weighted.py --raw /path/to/raw --workers 2

Writes ``E3a/P5_weighted.json`` in ``--raw``, which ``scripts/report.py`` reads.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from selene_stream.experiments import p5_weighted


def _one(job: Path) -> dict[str, Any]:
    spec = json.loads((job / "job.json").read_text())
    record = p5_weighted(int(spec["seed"]), float(spec["beta"]), job)
    cold = record["cold"]
    print(
        f"{job.name}: cold plain {cold['plain']:.4f} (recorded {cold['plain_recorded']:.4f}),"
        f" weighted {cold['weighted']:.4f}"
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only", nargs="*", default=None, help="job names, for a check")
    arguments = parser.parse_args()
    jobs = sorted(path.parent for path in (arguments.raw / "E3a").glob("*/job.json"))
    if arguments.only:
        jobs = [job for job in jobs if job.name in arguments.only]
    with ProcessPoolExecutor(arguments.workers) as pool:
        records = list(pool.map(_one, jobs))
    if arguments.only:
        print(json.dumps(records, indent=1))
        return
    target = arguments.raw / "E3a" / "P5_weighted.json"
    target.write_text(json.dumps(records, indent=1) + "\n")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
