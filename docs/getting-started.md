# Premiers pas

This page installs the library and runs three computations on synthetic data: the triangle of verdicts, then two co-clusterings. The tests of the repository run every Python block of this page and compare what it prints with the output shown.

## Install

```bash
pip install civiqhub-selene
```

The core and the ordinal family use the standard library only. Co-clustering needs NumPy, behind an optional extra:

```bash
pip install "civiqhub-selene[blocks]"
```

To run what is not released yet, install the development branch:

```bash
pip install "civiqhub-selene[blocks] @ git+https://github.com/civiqhub/civiqhub-selene@develop"
```

The distribution is named `civiqhub-selene`; the package is imported as `civiqhub_selene`. Python 3.11 or later is required.

## Count the votes of one item

A vote is a score on the agreement scale: an integer from -2 (strong disagreement) to +2 (strong agreement). {py:class}`~civiqhub_selene.ordinal.VoteCounts` holds how many votes each score received, with exact shares.

```python
from civiqhub_selene.ordinal import VoteCounts

counts = VoteCounts.from_scores([2, 2, 1, -1, -2, 2])
print(counts)
print(counts.total, counts[2], counts.shares[4])
```

```text
VoteCounts(1, 1, 0, 1, 3; 6 votes)
6 3 1/2
```

Each share is the count of a score over the number of votes, as an exact fraction: the score $+2$ holds $3$ of the $6$ votes, a share of $3/6 = 1/2$. [From the API to the formulas](model/api-to-formulas.md) lists the formulas of each public name.

## Place items in the triangle of verdicts

{py:class}`~civiqhub_selene.ordinal.VerdictTriangle` places each item of a consultation between *reject*, *debate* and *adopt*, reads its verdict and says how sure that verdict is:

```python
from civiqhub_selene.ordinal import Histograms, VerdictTriangle

items = Histograms(
    [
        VoteCounts((1, 2, 4, 20, 33), name="widen the pavement"),
        VoteCounts((25, 3, 2, 4, 26), name="close the street"),
        VoteCounts((30, 15, 6, 2, 1), name="remove the benches"),
    ]
)
for item in VerdictTriangle().estimate(items, seed=0).value.items:
    print(item.name, item.call, f"{item.certainty:.0%}")
```

```text
widen the pavement adopt 100%
close the street debate 100%
remove the benches reject 100%
```

[Le triangle des verdicts](verdicts/index.md) explains how to read the triangle and what each setting changes.

## Run a first co-clustering

Co-clustering arranges voters in groups and items in blocks, so that the votes of one group on one block look alike. The pair of a group and a block is a co-cluster.

The votes below are synthetic: {py:func}`~civiqhub_selene.blocks.synthetic.make_votes` draws them from a truth that it plants, here three groups of 16 voters and two blocks of 7 items.

```python
from civiqhub_selene.blocks import LatentBlockModel
from civiqhub_selene.blocks.synthetic import make_votes, single_memberships

votes, truth = make_votes(
    single_memberships((16, 16, 16)),
    single_memberships((7, 7)),
    seed=0,
)
print(votes)

model = LatentBlockModel(n_groups=3, n_blocks=2)
result = model.estimate(votes, seed=0)
print(result)
```

```text
VoteMatrix(48 voters x 14 items, 408 votes, 5 levels)
100.0% of the 672 cells shown, 60.7% of the shown cells voted
Result(latent_block_model 0.1.0)
SingleCoclustering(48 voters in 3 groups x 14 items in 2 blocks)
groups of 16, 15, 17 voters; blocks of 7, 7 items
group 0 x block 0: vote rate 0.88, typical score +2, 98 votes
group 0 x block 1: vote rate 0.44, typical score -2, 49 votes
group 1 x block 0: vote rate 0.57, typical score -2, 60 votes
group 1 x block 1: vote rate 0.94, typical score +2, 99 votes
group 2 x block 0: vote rate 0.39, typical score -1, 47 votes
group 2 x block 1: vote rate 0.46, typical score 0, 55 votes
```

Three things to notice:

- **The model is a value.** {py:class}`~civiqhub_selene.blocks.single.LatentBlockModel` is a frozen dataclass: its settings are its fields, and it reads nothing from the environment.
- **The seed is explicit.** The same votes, the same settings and the same seed give the same result.
- **The call is the same for every method.** {py:meth}`~civiqhub_selene.estimator.Estimator.estimate` is written once, for all estimators.

**What is estimated.** The model gives each voter $i$ a group $R_i$ and each item $j$ a block $C_j$, and each co-cluster $(q, l)$ the probabilities $F_{qls}$ of the states $s$ of a shown cell: an abstention, or a vote at one of the levels. Without survey weights, it maximises the classified log-likelihood

$$
\mathcal{L}_{\mathrm{c}} = \sum_{i, j, s} S_{ijs} \log F_{R_i C_j s} + \sum_{i} \log \pi_{R_i} + \sum_{j} \log \rho_{C_j},
$$

where $S_{ijs}$ is $1$ when the shown cell $(i, j)$ is in the state $s$, and $\pi_q$ and $\rho_l$ are the shares of the groups and of the blocks. {py:attr}`~civiqhub_selene.blocks.results.Coclustering.objective` is its value at the arrangement found. See [The latent block model](model/latent-block-model.md).

To build a matrix from your own votes, see the constructors of {py:class}`~civiqhub_selene.blocks.data.VoteMatrix`: `from_records`, `from_table`, `from_arrays` and `from_responses`.

### Survey responses

Use `VoteMatrix.from_responses` for a respondent-by-item table of ordinal scores.
Supply a mapping from each item identifier to its `OrdinalScale`. The keys give
the column order unless `items` supplies it explicitly. Pass unique voter
identifiers in table order. Each cell holds an integer score on the source scale
or a missing value (`None` or NaN). A boolean `shown` mask distinguishes an
unshown question from an abstention. By default every question is shown. A score
in a cell marked as not shown is refused.

Each item $j$ has its own scale $g_j$, with its $K_{g_j}$ levels, so that a shown
cell has $K_{g_j} + 1$ states: an abstention, or a vote at one of the levels of its
scale. Two items whose scales have the same scores share one scale
({py:class}`~civiqhub_selene.blocks.ItemScales`). In a co-cluster of
{py:class}`~civiqhub_selene.blocks.responses.OrdinalProbit`, the latent opinion,
normal of mean $\mu_{ql}$ and standard deviation $\sigma_{ql}$, is common to every
item, whatever its scale, and each scale cuts it by its own grid of thresholds.
{py:class}`~civiqhub_selene.blocks.responses.Thresholds` fixes the grid of each
scale, on the axis of levels or on the unit axis, or by hand; with
`mode="estimated"`, the inner thresholds of each scale are estimated. See
[Échelles par proposition](scales.md) and [The response models: items on several
scales](model/response-models.md#items-on-several-scales), equations
{eq}`eq-response-probit-by-scale` and {eq}`eq-response-axes`. `from_responses`
keeps the original ranks of each column and the direction of agreement; it does not
recode them onto a common grid.

A table whose items share one scale matches `from_records` on the same scores,
voters and items.

Give the optional `voter_weights` in row order, using one finite positive weight
per respondent. A survey row with zero weight can be removed before creating
the matrix. Both block models rescale the weights to average 1. In the
single-membership model they multiply each voter's response and group-membership
log terms. In the mixed-membership model they multiply each voter's marginal
log-likelihood and voter-specific regularisation term. Shared parameter updates
use the corresponding weighted counts. Item membership regularisation and
reported response counts keep their usual, unweighted definitions. The spectral
start and the reported `group_memberships` of the single-membership model are
not weighted. When the block-share term is neutral (a single block), the fitted
response parameters match those of a row duplication.

Build a `VoterCovariates` table with `VoterCovariates.from_records(votes, records)`.
Give one record per voter identifier and the same fields in each record, using
`None` for missing covariates. The constructor aligns the records to
`votes.voters`. The covariate table is available for analysis beside the matrix.

For a wide CSV with one row per voter, use `read_survey_csv` with the same
per-item scales. The reader is part of the input contract of the library. It
accepts an open text stream. A prepared semicolon CSV can specify ID, weight and
covariate columns separately:

```python
from io import StringIO

from civiqhub_selene.blocks import OrdinalScale, read_survey_csv

records = StringIO("responseid;Q1;Q2;weight;mode\nA;2;5;1.25;web\nB;;2;0.75;phone\n")
five = OrdinalScale((1, 2, 3, 4, 5))
survey_votes, survey_covariates = read_survey_csv(
    records,
    item_scales={"Q1": five, "Q2": five},
    weight_column="weight",
    covariate_columns=("mode",),
    delimiter=";",
    unshown_label="",
)
```

For a file, open it with `newline=""` and `encoding="utf-8-sig"` in place of
`StringIO`. Declare the full scale of each question, even if some ranks are
unobserved. The example uses `unshown_label=""` to exclude blank cells from
the likelihood, as when the prepared data have no indication that the question
was presented. By default, blank scores count as abstentions. Covariate values
are read as text and an empty covariate is represented by `None`.

## Read the result

A {py:class}`~civiqhub_selene.types.Result` carries a value and its provenance. Here the value is a {py:class}`~civiqhub_selene.blocks.results.SingleCoclustering`.

```python
coclustering = result.value
print(coclustering.groups)
print(coclustering.group_of("v1"))
print(coclustering[1, 1])

provenance = result.provenance
print(provenance.method, provenance.seed)
print(result.fingerprint())
```

```text
Partition(48 voters in 3 mixed groups: 16, 15, 17)
VoterGroup(index=0, 16 voters, share=0.333)
Cocluster(group=1, block=1, vote_rate=0.943, typical_score=+2, n_votes=99)
latent_block_model 0.1.0 0
d00f9fe3f69a743e
```

The fingerprint identifies the computation: the method and its version, the settings, the seed and the input. Two results with the same fingerprint come from the same computation ([The estimation](model/estimation.md#determinism-and-provenance)).

Each co-cluster holds a vote rate $\nu_{ql}$ and the shares $p_{qlk}$ of its votes over the levels: a shown cell of the co-cluster is an abstention with the probability $1 - \nu_{ql}$, and a vote at the level $k$ with the probability $\nu_{ql} \, p_{qlk}$ ([The response models](model/response-models.md)). The memberships of a single-membership result are a soft reading of its arrangement, not probabilities of error, and the result carries no uncertainty ([Reading the results](model/reading-results.md)).

## A result can be an explained absence

When there is nothing to compute, a method does not raise and does not return a default: it returns a result without a value, which says why.

```python
from civiqhub_selene.blocks import VoteMatrix

no_votes = VoteMatrix.from_records([], voters=["ana", "ben", "cleo"], items=["p1", "p2"])
absent = model.estimate(no_votes)
print(absent.is_available)
print(absent.unavailable.reason, "-", absent.unavailable.detail)
```

```text
False
no_votes - the matrix holds no vote
```

Reading `absent.value` raises {py:class}`~civiqhub_selene.errors.UnavailableError`. Test `is_available` first. A co-clustering of $Q$ groups and $L$ blocks exists only on a matrix with at least one vote, at least $\max(2, Q)$ voters with a vote and at least $\max(2, L)$ items with a vote ([The data](model/data.md#when-a-result-exists)).

## Start from a spectral arrangement

A block model only reaches a local optimum: where it starts decides much of where it ends. By default each start is random. {py:class}`~civiqhub_selene.blocks.starts.SpectralStart` starts from the arrangement of regularised spectral co-clustering (Qin and Rohe 2013; Rohe, Qin and Yu 2016), which usually reaches the best optimum in one start:

```python
from civiqhub_selene.blocks import SpectralStart

spectral = LatentBlockModel(n_groups=3, n_blocks=2, n_starts=1, initialization=SpectralStart())
found = spectral.estimate(votes, seed=0).value
print(found.groups.agreement_with(coclustering.groups))
```

```text
1.0
```

The start is a setting of the model: it enters the provenance of the result. {py:func}`~civiqhub_selene.blocks.spectral.spectral_embedding` gives the embedding itself, to read its spectrum before choosing a shape. The spectral start divides the matrix $\mathbf{X}$ of the votes by the square roots of its regularised degrees,

$$
\mathbf{X}_\tau = (\mathbf{D}_{\mathrm{r}} + \tau_{\mathrm{r}} \mathbf{I})^{-1/2} \, \mathbf{X} \, (\mathbf{D}_{\mathrm{c}} + \tau_{\mathrm{c}} \mathbf{I})^{-1/2},
$$

and groups the rows of its leading singular vectors by k-means ([The starts](model/initialization.md#the-spectral-start)).

## Let a voter follow several groups

{py:class}`~civiqhub_selene.blocks.mixed.MixedMembershipBlockModel` gives each voter a degree of membership to each group, and one role per block: the group it follows on that block. Below, eight voters are drawn half in group 0 and half in group 1.

```python
import numpy as np

from civiqhub_selene.blocks import MixedMembershipBlockModel

shared = np.vstack([single_memberships((16, 16, 16)), [[0.5, 0.5, 0.0]] * 8])
mixed_votes, _ = make_votes(shared, single_memberships((7, 7)), seed=0)
mixed = MixedMembershipBlockModel(n_groups=3, n_blocks=2, initialization=SpectralStart())
value = mixed.estimate(mixed_votes, seed=0).value
print(repr(value))
print(value.role_changes())
```

```text
MixedCoclustering(56 voters in 3 groups x 14 items in 2 blocks)
[[17  0  4]
 [ 0 15  2]
 [ 2  0 16]]
```

`role_changes()` counts the voters by the group they follow on block 0 (rows) and on block 1 (columns): off the diagonal, a voter changes role from one block to the other.

The mixed-membership model computes the observed log-likelihood $\mathcal{L}$ exactly, over the $Q^L$ profiles of a voter, and maximises it with Dirichlet priors on the memberships $\theta_{iq}$ and $\phi_{jl}$. Without survey weights,

$$
\mathcal{J} = \mathcal{L} + (\alpha - 1) \sum_{i, q} \log \theta_{iq} + (\beta - 1) \sum_{j, l} \log \phi_{jl},
$$

with $\alpha$ and $\beta$ its {py:attr}`~civiqhub_selene.blocks.MixedMembershipBlockModel.voter_concentration` and {py:attr}`~civiqhub_selene.blocks.MixedMembershipBlockModel.item_concentration`. The value reports $\mathcal{J}$ as its objective and $\mathcal{L}$ as {py:attr}`~civiqhub_selene.blocks.results.MixedCoclustering.log_likelihood`. See [The mixed-membership model](model/mixed-membership.md).

## Draw the result

{py:mod}`civiqhub_selene.viz` turns a result into NetworkX graphs and draws them with Matplotlib. It needs the `viz` extra:

```bash
pip install "civiqhub-selene[viz]"
```

A graph carries the numbers of the result: one node per group and per block, one edge per co-cluster.

```python
from civiqhub_selene import viz

graph = viz.coclustering_graph(coclustering)
print(graph.number_of_nodes(), graph.number_of_edges())
```

```text
5 6
```

Each `draw_*` and `plot_*` function draws on Matplotlib axes and returns them:

<!-- not run: it writes files -->

```python
viz.draw_coclustering(coclustering).figure.savefig("coclustering.png")
viz.plot_vote_matrix(votes, coclustering).figure.savefig("matrix.png")
viz.draw_roles(value).figure.savefig("roles.png")
```

The [examples](examples.md) run the whole inference, from a CSV file to the figures.

## Next

- [Le triangle des verdicts](verdicts/index.md) reads where a group agrees, where it is divided, and how sure each reading is.
- [Examples](examples.md) are notebooks that run the single-membership and the mixed-membership models from end to end.
- [Finding your way](library-map.md) says which module holds what.
- The [Mathematical model](model/index.md) derives what each method computes, in one notation.
- [Architecture](architecture.md) explains the contract behind `estimate` and how to add a method.
- The [reference](reference/index.md) documents every public name.
