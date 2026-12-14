# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Run the jobs of one experiment of PROTOCOL.md in parallel.

    python scripts/experiments.py E3a --out /path/to/raw --workers 4 [--seeds 0 1 2]

Each job writes its raw records in a directory of its own under ``--out/<experiment>``; a
job whose directory already holds ``job.json`` is skipped, so an interrupted run resumes.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from selene_stream.experiments import SEEDS, execute, job_name, jobs


def _one(job: dict[str, Any], directory: Path) -> tuple[str, float]:
    tic = time.perf_counter()
    execute(job, directory)
    return job_name(job), time.perf_counter() - tic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["E2", "E3a", "E3b", "E4", "E7"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    arguments = parser.parse_args()
    directory = arguments.out / arguments.experiment
    directory.mkdir(parents=True, exist_ok=True)
    todo = [
        job
        for job in jobs(arguments.experiment, tuple(arguments.seeds))
        if not (directory / job_name(job) / "job.json").exists()
    ]
    print(f"{arguments.experiment}: {len(todo)} jobs", flush=True)
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        futures = [pool.submit(_one, job, directory) for job in todo]
        for future in as_completed(futures):
            name, seconds = future.result()
            print(f"  {name}: {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
