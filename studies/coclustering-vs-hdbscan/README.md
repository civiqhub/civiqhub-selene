# Study: co-clustering and HDBSCAN on synthetic votes

Does a density method, HDBSCAN, find the groups of voters that the co-clustering of SELENE
finds, and does it find groups where there are none? This study answers on synthetic data
only, under a protocol written before the full run: [`PROTOCOL.md`](PROTOCOL.md).

It is not part of the engine. It depends on scikit-learn (BSD-3-Clause), which
`civiqhub_selene` never imports, and it is never published to PyPI.

## What it compares

The two methods do not study the same object. The latent block model partitions the voters
and the items at once and says how each group votes on each block; HDBSCAN clusters the
voters only, in a space that has to be chosen, and leaves points as noise. The protocol
compares them on what they share: the groups of voters, the absence of groups, their
stability, and the prediction of held-out votes. Blocks of items and mixed memberships are
out of the protocol; the exploratory notebooks below look at them.

| Module | Content |
| --- | --- |
| `generators.py` | Eight synthetic collectives: four from `make_votes` (planted, sparse, weak, mixed), a null, and three from a graded response model on continuous ideal points (continuum, 2-D blobs, 2-D moons) |
| `representations.py` | What HDBSCAN reads: mean L1 distance on shared votes, PCA of the mean-imputed levels, the spectral embedding of the engine |
| `methods.py` | The block model with the shape chosen by the ICL, and HDBSCAN on a grid of 18 configurations |
| `metrics.py` | ARI and AMI under three conventions for noise |
| `stability.py` | Stability by pairs of 80 % subsamples of the voters |
| `prediction.py` | Log-probability of held-out votes against a baseline without groups |
| `run.py` | The grid, `runs.csv`, `summary.md` and `versions.json` |

## Exploratory notebooks: blocks of propositions, mixed voters, bridging

After the protocol, three notebooks ask what the difference between the co-clustering (OLBM,
MM-OLBM) and HDBSCAN reveals, and how both can serve bridging features. They are
exploratory: nothing in them was fixed before the runs, and they say so.

| Notebook | Question |
| --- | --- |
| [`01_proposition_clusters`](notebooks/01_proposition_clusters.ipynb) | What does it mean when the blocks of propositions and the clusters of HDBSCAN are as many, or not? |
| [`02_voter_groups_and_mixed_voters`](notebooks/02_voter_groups_and_mixed_voters.ipynb) | Do the noise of HDBSCAN and the mixedness of the MM-OLBM point at the same voters? Can either tell two camps from one cloud? |
| [`03_bridging`](notebooks/03_bridging.ipynb) | What do groups, blocks, mixed memberships and noise add to the bridging functions of Blair et al. (2026), to score propositions and to write new ones? |

| Module | Content |
| --- | --- |
| `designs.py` | Designed collectives with a truth on the voters and on the items: blocks named by their regime, mirror blocks, a gradient of items, an ideal-point model, uneven participation |
| `items.py` | What HDBSCAN reads of an item (histogram, profile, spectral, histogram per group), and the mixed-membership model at a given shape |
| `voters.py` | Six low-dimensional lenses on the voters, to ask HDBSCAN whether there are camps |
| `bridging.py` | Pairwise disagreement, harmonic pairwise disagreement and p-mean with their estimators for partial votes, group-aware consensus, and three proposals of this study: pairwise disagreement from groups, group rates shrunk toward their block, splits weighted by block |
| `brief.py` | A bridging brief read from a co-clustering: fault lines, shared ground, near bridges; aggregates only |
| `explore.py` | The experiments on ten seeds behind the tables of the notebooks, written to `results/exploration/` |

```bash
python -m pip install -e ".[viz]" -e studies/coclustering-vs-hdbscan --group studies/coclustering-vs-hdbscan/pyproject.toml:notebooks
cd studies/coclustering-vs-hdbscan
OMP_NUM_THREADS=1 python -m selene_compare.explore --out results/exploration --workers 4
python notebooks/run_notebooks.py
```

The experiments take about 25 minutes on 4 cores and their tables are committed in
`results/exploration/`; the notebooks then run in about 90 seconds each and are saved with
their outputs. What they found is summarised in [`notebooks/README.md`](notebooks/README.md).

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
