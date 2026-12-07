# Report: co-clustering and HDBSCAN on synthetic votes

Run of 2026-12-07, civiqhub-selene 0.4.0.dev0 (develop `7d18160`), scikit-learn 1.9.1,
NumPy 2.5.5, Python 3.13. Grid of [`PROTOCOL.md`](../PROTOCOL.md): 8 generators × 10 seeds at
300 voters × 40 items, plus `planted` and `null` at 100 and 1,000 voters (120 collectives,
19 configurations each). Tables: [`summary.md`](summary.md), [`sensitivity.md`](sensitivity.md);
confirmation on fresh seeds 10 to 19: [`confirmation/`](confirmation/). Synthetic data only.

## Answers to the protocol

**1. Recovery of planted groups.** The block model recovers the groups it was built for
(ARI 1.00 on `planted` and `planted_weak`, 0.92 on `planted_sparse`). The primary HDBSCAN
configuration (`pca3/15/single`, fixed in advance) does so only on `planted` at 300 voters
and more (ARI 0.99); elsewhere it returns a single cluster (ARI about 0).

**2. Saying there are no groups.** On `null`, both say "one group" on 10 of 10 seeds. On
`continuum`, the block model finds 5 groups on 10 of 10 seeds (the top of its grid), HDBSCAN
primary none. By the criterion of the protocol, **the block model is not fit to say "there
are groups"** when opinions vary continuously: its groups are then a summary, not a finding.
They still predict held-out votes better (gain 0.25 nats per cell against 0.00), which is
why the ICL keeps them.

**3. Sparsity (about 15 % of votes).** The block model holds (ARI 0.92). Every HDBSCAN
configuration fails (best 0.39, mean of the grid under 0.2): with few shared votes, the
distances and the projections are mostly noise.

**4. Stability.** The block model is stable (0.78 to 1.00 over pairs of 80 % subsamples).
HDBSCAN primary is high only on `planted` at 300 and 1,000 voters (0.92 and 1.00) and low
elsewhere (0.05 to 0.70).

**5. Prediction of held-out votes.** The block model has the best gain over the baseline on
every generator but one, including generators it does not describe. The exception is
`blobs_2d`, where HDBSCAN on the spectral embedding does better (0.25 to 0.27 nats per cell
against 0.18 to 0.19).

**Decision criterion.** HDBSCAN primary does not match the block model on `blobs_2d` or
`moons_2d` (ARI 0.00 and 0.01 against 0.81 and 0.26). On this pre-registered criterion,
HDBSCAN as specified adds nothing.

## A finding outside the protocol, confirmed on fresh seeds

The sensitivity table shows one configuration doing better than the primary one:
**HDBSCAN on the spectral embedding of the engine** (`spectral3`, 15, single cluster
allowed). It was spotted after the grid, so it was checked on 10 new seeds per generator
(`confirmation/`) before being reported:

| Generator | Block model | HDBSCAN `spectral3/15/single` (grid / fresh seeds) |
| --- | ---: | ---: |
| planted | 1.00 | 1.00 / 1.00 |
| planted_weak | 1.00 | 0.97 / 0.97 |
| mixed | 0.55 | 0.52 / 0.51 |
| blobs_2d | 0.81 / 0.75 | 0.92 / 0.91 |
| moons_2d | 0.26 / 0.30 | 0.05 / 0.05 |
| planted_sparse | 0.92 / 0.91 | 0.02 / 0.02 |
| Structure found in null | 0 / 10 | 0 / 10 |
| Structure found in continuum | 10 / 10 | 0 / 10 |

It recovers blobs better than the block model, and it does not invent groups on a continuum.
It fails on sparse votes and on non-convex shapes (moons), and the block model predicts
held-out votes better everywhere except on these blobs. The configuration uses the engine's own spectral
start: the two methods are complementary, not rivals.

## What this means for SELENE

- The block model stays the method that gives groups *and* blocks, holds on sparse votes,
  and predicts best. Its weakness is interpretive: it always finds groups when opinions are
  continuous, and its ICL grid of up to 5 groups was hit on `continuum`, `mixed`, `blobs_2d`
  and `moons_2d`.
- A density check on the spectral embedding is a cheap, credible diagnostic of "are these
  groups real or a cut of a continuum", run next to the block model. It is not a verdict and
  not a replacement.
- The conventions for noise change the reading completely when HDBSCAN leaves most points
  as noise: on one sparse collective, ARI 0.01 with noise counted and 1.00 on the 5 % of
  voters it placed. Noise as one cluster and as singletons differ by up to 0.26. Any public
  comparison has to show all three, with the coverage.

## Limits

- Synthetic data, 40 items, 5 levels, MCAR abstentions on the graded-response generators.
  No real collective has been run.
- `mixed` has no clean truth: the score uses the dominant group of each voter. Neither method
  here models shared memberships; the mixed-membership model of the engine does, and was not
  run.
- The ICL grid stops at 5 groups and 3 blocks; a wider grid would change the number of groups
  found on continuous data, not the conclusion.
- 10 seeds per cell: differences below about 0.05 of ARI are not meaningful.
