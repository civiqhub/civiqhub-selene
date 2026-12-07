# Protocol: co-clustering and HDBSCAN on synthetic votes

Status: written on 2026-12-07, before the full grid was run. A small probe of 300 voters and
40 items had been run first (see *Deviations and prior looks*), so this protocol is not blind
to every result. Any change after the first full run is listed at the end of this file, with
its date and reason.

## What is compared

- **Co-clustering**: `LatentBlockModel` of `civiqhub_selene.blocks` (one group per voter, one
  block per item, ordinal probit response model, `SpectralStart()`, engine defaults otherwise).
  The shape `(Q, L)` is chosen by the integrated completed likelihood (ICL) over
  `Q in 1..5` and `L in 1..3`.
- **HDBSCAN**: `sklearn.cluster.HDBSCAN` on the voters only. HDBSCAN needs points or
  distances, so it is run on three representations of the votes:
  - `l1`: mean absolute difference of levels over the items both voters voted on, divided by
    `K - 1`; a pair with no item in common is at distance 1 (`metric="precomputed"`);
  - `pca3`: the matrix of levels with every missing cell (not shown or abstention) replaced
    by the mean of its item, centred, projected on its 3 first principal components (the
    representation Polis uses for its own groups);
  - `spectral3`: the 3 leading voter vectors of the regularised spectral embedding of the
    engine (`spectral_embedding`, encoding `states`), each row scaled to unit length.

  `min_cluster_size` takes the values 5 (the scikit-learn default), 15 and 30;
  `min_samples` is left at its default (equal to `min_cluster_size`), and
  `allow_single_cluster` at `False` (default) and `True`.

The **primary HDBSCAN configuration**, fixed in advance, is `pca3`, `min_cluster_size=15`,
`allow_single_cluster=True`. Every other configuration is reported as a sensitivity
analysis. The best configuration over the grid, chosen with the truth, is also reported as
an *oracle*: it is an optimistic upper bound, not a result HDBSCAN can claim.

## Generators

All data are synthetic, 5 levels, voters `v1...`, items `i1...`.

| Name | Truth of the voters | How it is drawn |
| --- | --- | --- |
| `planted` | 3 groups | `make_votes`, 3 groups × 2 blocks, default tables of the engine |
| `planted_sparse` | 3 groups | the same with every vote rate multiplied by 0.25 (about 15 % of votes) |
| `planted_weak` | 3 groups | the same with the latent means pulled halfway to the neutral level |
| `mixed` | 3 groups, dominant one | `make_votes` where 40 % of voters split 0.6 / 0.4 between two groups |
| `null` | none (1 group) | `make_votes`, 1 group × 1 block, neutral mean, spread 1 |
| `continuum` | none | graded response model: ideal points on one axis, standard normal |
| `blobs_2d` | 3 groups | graded response model: ideal points in 2 dimensions, 3 Gaussian blobs with a spread of their own |
| `moons_2d` | 2 groups | graded response model: ideal points on two interleaved half circles |

`continuum`, `blobs_2d` and `moons_2d` are not drawn from a latent block model: the votes of
a voter depend on a continuous position, so they break the conditional independence the
block model assumes inside a co-cluster. They exist so that the block model does not only
play at home.

Sizes: 300 voters and 40 items for every generator, 10 seeds (0 to 9) per generator. The
size sweep (100, 300, 1,000 voters) runs on `planted` and `null` only.

## Questions and metrics

1. **Recovery of the groups of voters**, on generators with a truth: adjusted Rand index
   (ARI) and adjusted mutual information (AMI) with the truth. HDBSCAN leaves points as
   noise, and the three conventions give different numbers, so all three are reported:
   `noise_as_cluster` (all noise points form one cluster), `noise_as_singletons` (each noise
   point is its own cluster) and `clustered_only` (the score on the points HDBSCAN placed,
   together with their share, the *coverage*).
2. **Saying there are no groups**, on `null` and `continuum`: the number of clusters found
   (1, or 0 for HDBSCAN when all points are noise, is the right answer) and the share of
   seeds with a false structure (2 clusters or more).
3. **Robustness to sparsity**: question 1 on `planted_sparse` against `planted`.
4. **Stability**: 5 pairs of subsamples of 80 % of the voters, drawn without replacement;
   each method is run on both, and the ARI of the two partitions on the voters they share
   (noise as one cluster) is averaged. The block model keeps the shape the ICL chose on the
   full data, to keep the cost bounded.
5. **Prediction of held-out votes**: 10 % of the shown cells are held out at random. The
   block model predicts the state of a cell (abstention or level) by its co-cluster
   (`log_probability`). HDBSCAN predicts it by the distribution of the states of the item
   inside the cluster of the voter, with an add-½ smoothing; a noise point gets the
   distribution of the item over all voters. The baseline, without groups, is that last
   distribution for every voter. The score is the mean log-probability per held-out cell
   and its gain over the baseline.

## What would change the conclusion

- HDBSCAN is useful next to co-clustering if its primary configuration matches the block
  model's ARI within 0.05 on `blobs_2d` or `moons_2d`, or beats it there, while not finding
  a false structure on `null` in more than 2 of 10 seeds.
- The block model is not fit to say "there are groups" if it finds 2 groups or more on
  `continuum` in more than 2 of 10 seeds.

## Rules

- Synthetic data only; no individual membership leaves the run. The results hold scores
  aggregated per run, never a label per voter.
- Every run records the version of the engine and of scikit-learn, and the fingerprint of
  each vote matrix.

## Deviations and prior looks

- 2026-12-07, before this protocol: probe of `planted`, `planted_sparse`, `null`, `continuum`
  and a bridge structure on 3 to 5 seeds (the first `continuum` was drawn with abstentions
  instead of hidden cells). It showed the block model choosing 5 groups on the continuum
  and HDBSCAN collapsing into noise when sparse; the primary HDBSCAN configuration above
  was chosen after seeing it.
- 2026-12-07, after the full grid: the sensitivity table showed `spectral3/15/single` doing
  better than the primary configuration. It was checked, without any change of code or
  setting, on fresh seeds 10 to 19 of every generator (`python -m selene_compare.run
  --confirm`, `results/confirmation/`). The primary configuration and the criteria were not
  changed; the report keeps both readings apart.
- 2026-12-07: the first launch of the full grid ran 4 workers with multi-threaded BLAS and
  was stopped before writing anything; the grid was run again with one thread per worker.
  Results do not depend on the number of threads.
