# Exploratory notebooks: MM-OLBM, HDBSCAN and bridging

Three notebooks on what the difference between the co-clustering of SELENE (OLBM, MM-OLBM)
and HDBSCAN reveals, and on what both bring to bridging features. Bridging is taken from
Blair, de Raaij, Procaccia, Rubin-Toles, Shah, Si and Wang,
["The Structure of Bridging"](https://procaccia.info/wp-content/uploads/2026/02/bridging.pdf)
(2026).

**Synthetic data only.** Every collective is drawn from a known truth by
`selene_compare.designs` or by the generators of the protocol. No real vote, and no output
is the group, the role or the noise of one voter.

**Exploratory.** Unlike the protocol of the study (`../PROTOCOL.md`), nothing here was fixed
before the runs. The numbers below are observations on these designs (300 voters, 60
propositions, ten seeds), not general laws.

| Notebook | Question |
| --- | --- |
| [`01_proposition_clusters`](01_proposition_clusters.ipynb) | What does it mean when the blocks of propositions and the clusters of HDBSCAN are as many, or not? |
| [`02_voter_groups_and_mixed_voters`](02_voter_groups_and_mixed_voters.ipynb) | Do the noise of HDBSCAN and the mixedness of the MM-OLBM point at the same voters? Can either tell two camps from one cloud? |
| [`03_bridging`](03_bridging.ipynb) | What do groups, blocks, mixed memberships and noise add to the bridging functions of the paper, to score propositions and to write new ones? |

## Run them

From the root of the repository:

```bash
python -m pip install -e ".[viz]" -e studies/coclustering-vs-hdbscan \
    --group studies/coclustering-vs-hdbscan/pyproject.toml:notebooks
cd studies/coclustering-vs-hdbscan
python notebooks/run_notebooks.py                      # the three, about 90 s each
python notebooks/run_notebooks.py 03_bridging.ipynb    # one
```

The notebooks are saved with their outputs. Their live cells use one seed and are meant to
be changed (the seed, the design, `min_cluster_size`, the sizes of the camps). Their tables
"over ten seeds" read `../results/exploration/*.csv`, which are committed; to write them
again (about 25 minutes on 4 cores):

```bash
OMP_NUM_THREADS=1 python -m selene_compare.explore --out results/exploration --workers 4
```

`figures.py` holds the helpers the three notebooks share. The notebooks are not run in CI;
the code they call is tested in `../tests`.

## What they found

### Blocks of propositions (notebook 01)

A block is a set of propositions that every group of voters answers alike. A cluster of
HDBSCAN is a dense region in a space that has to be chosen: the histogram of a proposition
(`histogram`), who stands above or below its mean (`profile`), the spectral embedding of the
engine (`spectral`), or one histogram per group of the co-clustering (`group_histogram`).

* **The two counts are not the same kind of number**, and equal counts are neither needed
  nor enough for the two to agree. With `min_cluster_size` 5, when the count of HDBSCAN
  equals the number of blocks, the partitions are the same (79 of 80 fits, the last at ARI
  0.98). With `min_cluster_size` 3, 19 of 81 such coincidences are different partitions
  (ARI down to 0.56). When the number of blocks is *set* to the count of HDBSCAN, the ARI
  goes from 0.09 to 1.00 depending on the design and the space.
* **Same count and same partition in `histogram`**: a block is a regime (approved, rejected,
  split). Who approves does not change the grouping.
* **Same count, different partitions**: `histogram` cuts by *how much* a proposition is
  approved; the blocks and `profile` cut by *who* approves. Both are right.
* **Fewer clusters in `histogram` than blocks**: blocks that share a regime and differ by
  who approves (3 or 4 clusters for 5 blocks on ten seeds of ten). `histogram` also puts
  "splits two camps" and "everyone is undecided" in one cluster.
* **Many blocks, one cluster in every space, a flat ICL curve**: a gradient of propositions
  cut into bins (6 or 7 blocks; HDBSCAN returns one cluster on every seed in three spaces
  of four).
* **Extra small blocks**: propositions between two blocks. With 20 % of them, the ICL gives
  the OLBM 6 or 7 blocks for 3 planted. The MM-OLBM at the planted shape finds them
  (mixedness 0.47 against 0.00, AUC 1.00); the noise of HDBSCAN is specific but not
  sensitive (9 % to 47 % of them, 0 % to 4 % of the others).

### Voters (notebook 02)

* The mixedness of the MM-OLBM and the noise of HDBSCAN both point at voters planted between
  two groups (AUC 0.78 and 0.73), and do not carry the same information: the mixedness comes
  with roles block by block, and has a floor (0.19 on voters planted in one group, because
  some blocks cannot tell the groups apart); the noise only says "not in a dense region".
* With uneven participation the mixedness holds (AUC 0.73) and HDBSCAN weakens (0.58): the
  camps stop being dense regions.
* The OLBM returns groups whenever the votes have any structure: 3 or 4 on a cloud of
  opinions with no camps, 5 on a continuum, 4 or 5 for 3 planted when 30 % of the voters
  sit between two groups. HDBSCAN, through at least one of six lenses, sees camps on every seed
  where groups are planted and participation is even, and on no seed where there are none.
  It misses them on 6 seeds of 10 when participation is uneven, and no single lens is right
  everywhere.

### Bridging (notebook 03)

* **Scores.** The pairwise disagreement of the paper can be computed from the groups of the
  co-clustering (`PD lbm`): same ranking on complete votes (Kendall's tau 0.99 on one draw),
  and 0.02 to 0.07 of tau better than the plug-in estimate when fewer than a third of the
  cells are observed, on collectives drawn from a block model and from an ideal-point model
  alike. The group-aware consensus is more stable on the groups of the OLBM than on those of
  the Polis pipeline with 10 % of the cells; above that, only on the block-model collective.
* **Splits weighted by block.** When one subject is expressed by 30 propositions of 60, the
  unweighted scores of the other blocks move by -28 % to +7 %; weighted by block they stay
  within 5 %.
* **A bridging brief.** The table of co-clusters, read as approval rates, names the pairs of
  groups most opposed, the blocks on which they split, the block on which they agree, and,
  in a divisive block, the propositions its coldest group rejects least. On the test
  collective these "near bridges" are propositions planted between a divisive block and
  another one.
* **Voters with two roles.** The MM-OLBM counts the voters who follow the approving group on
  each of two opposed blocks (11 of 300 on the test collective, all planted between two
  groups).
* **HDBSCAN.** In `histogram`, it leaves as noise a regime too rare to be a cluster (3
  bridging propositions of 60: exactly those 3). On the voters, "one cluster through every
  lens" says that a score that names groups would describe camps that are not there.

## Limits

* Synthetic collectives with well-separated regimes; whether real collectives look like any
  of them is not known from these notebooks.
* The MM-OLBM has no criterion for its shape: it is fitted at the planted shape or at the
  one the ICL chose for the OLBM, and it enumerates at most 4096 profiles.
* The answers of HDBSCAN depend on the space, on the lens and on `min_cluster_size`.
* `PD lbm`, the weights by block, the brief and its thresholds are proposals of this study.
  None is in the engine, and none was tried on a real collective.
* Nothing here shows that a proposition written from a brief is more bridging than one
  written without it: only real participants can show that.
