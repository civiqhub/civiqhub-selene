# Study: co-clustering and HDBSCAN on synthetic votes

Does a density method, HDBSCAN, find the groups of voters that the co-clustering of SELENE
finds, and does it find groups where there are none? This study answers on synthetic data
only, under a protocol written before the full run: [`PROTOCOL.md`](PROTOCOL.md).

It is not part of the engine. It depends on scikit-learn (BSD-3-Clause), which
`civiqhub_selene` never imports, and it is never published to PyPI.

## What it compares

The two methods do not study the same object. The latent block model partitions the voters
and the items at once and says how each group votes on each block; HDBSCAN clusters the
voters only, in a space that has to be chosen, and leaves points as noise. They are compared
on what they share: the groups of voters, the absence of groups, their stability, and the
prediction of held-out votes. Blocks of items, mixed memberships and the verdicts of the
triangle have no counterpart in HDBSCAN and are out of scope.

| Module | Content |
| --- | --- |
| `generators.py` | Eight synthetic collectives: four from `make_votes` (planted, sparse, weak, mixed), a null, and three from a graded response model on continuous ideal points (continuum, 2-D blobs, 2-D moons) |
| `representations.py` | What HDBSCAN reads: mean L1 distance on shared votes, PCA of the mean-imputed levels, the spectral embedding of the engine |
| `methods.py` | The block model with the shape chosen by the ICL, and HDBSCAN on a grid of 18 configurations |
| `metrics.py` | ARI and AMI under three conventions for noise |
| `stability.py` | Stability by pairs of 80 % subsamples of the voters |
| `prediction.py` | Log-probability of held-out votes against a baseline without groups |
| `run.py` | The grid, `runs.csv`, `summary.md` and `versions.json` |

## Run it

From the root of the repository:

```bash
python -m pip install -e ".[blocks]" -e studies/coclustering-vs-hdbscan --group studies/coclustering-vs-hdbscan/pyproject.toml:test
cd studies/coclustering-vs-hdbscan
pytest
OMP_NUM_THREADS=1 python -m selene_compare.run --out results --workers 4
```

The full grid draws 120 collectives and takes some minutes on 4 cores. `--quick` runs a
small grid in seconds. The results hold scores per collective and method, never the group
of a voter.

## Results

Reading them: [`results/REPORT.md`](results/REPORT.md). Tables:
[`results/summary.md`](results/summary.md) (primary and oracle configurations) and
[`results/sensitivity.md`](results/sensitivity.md) (every configuration), from
[`results/runs.csv`](results/runs.csv), with the versions in
[`results/versions.json`](results/versions.json). The check on fresh seeds lives in
[`results/confirmation/`](results/confirmation/) (`--confirm`).
