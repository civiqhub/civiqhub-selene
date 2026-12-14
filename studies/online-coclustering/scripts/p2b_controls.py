# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Added after the freeze, read by no verdict: the coupled transient of P2b on the stream of
E3b (:func:`selene_stream.experiments.coupled_transient`), for every seed and pass period.

    python scripts/p2b_controls.py --raw /path/to/raw --workers 2

Writes ``E3b/P2b_coupled.json`` in ``--raw``, which ``scripts/report.py`` reads next to the
two other controls of P2b (instrumental variable, bound of the plateau), computed from the
records of E3b themselves.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from selene_stream.experiments import SEEDS, coupled_transient


def _one(job: tuple[int, int]) -> dict[str, Any]:
    seed, pass_every = job
    record = coupled_transient(seed, pass_every)
    print(f"seed {seed}, R {pass_every}: 1 - kappa {1 - record['kappa']:.4f}")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    arguments = parser.parse_args()
    jobs = [(seed, pass_every) for pass_every in (5, 20) for seed in SEEDS]
    with ProcessPoolExecutor(arguments.workers) as pool:
        records = list(pool.map(_one, jobs))
    target = arguments.raw / "E3b" / "P2b_coupled.json"
    target.write_text(json.dumps(records) + "\n")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
