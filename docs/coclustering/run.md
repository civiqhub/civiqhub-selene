# Run a co-clustering

Co-clustering arranges voters in groups and items in blocks, so that the votes of one group on one block look alike. The pair of a group and a block is a co-cluster. This page runs the two models of the library, reads a result, starts a model from a spectral arrangement and draws the result. It needs the `blocks` extra, and the `viz` extra for the figures. The tests of the repository run every Python block of this page and compare what it prints with the output shown. The data are synthetic.

| Model | A voter belongs to | Use it when |
| --- | --- | --- |
| {py:class}`~civiqhub_selene.blocks.LatentBlockModel` | One group | You want one partition of the voters, simple to read and to compare |
| {py:class}`~civiqhub_selene.blocks.MixedMembershipBlockModel` | Several groups, one per block of items | Some voters side with one group on some items and with another on others |

## Run a model

{py:func}`~civiqhub_selene.blocks.synthetic.make_votes` draws votes from a truth that it plants, here three groups of 16 voters and two blocks of 7 items. [Load votes](load-votes.md) builds a matrix from your own votes.

```python
from civiqhub_selene.blocks import LatentBlockModel
from civiqhub_selene.blocks.synthetic import make_votes, single_memberships

votes, truth = make_votes(
    single_memberships((16, 16, 16)),
    single_memberships((7, 7)),
    seed=0,
)
model = LatentBlockModel(n_groups=3, n_blocks=2)
result = model.estimate(votes, seed=0)
print(result.value)
```

```text
SingleCoclustering(48 voters in 3 groups x 14 items in 2 blocks)
groups of 16, 15, 17 voters; blocks of 7, 7 items
group 0 x block 0: vote rate 0.88, typical score +2, 98 votes
group 0 x block 1: vote rate 0.44, typical score -2, 49 votes
group 1 x block 0: vote rate 0.57, typical score -2, 60 votes
group 1 x block 1: vote rate 0.94, typical score +2, 99 votes
group 2 x block 0: vote rate 0.39, typical score -1, 47 votes
group 2 x block 1: vote rate 0.46, typical score 0, 55 votes
```

The model gives each voter a group and each item a block, and each co-cluster the probability of an abstention and of a vote at each level. It maximises the classified log-likelihood of the votes ([The latent block model](../model/latent-block-model.md)).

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

The fingerprint identifies the computation: the method and its version, the settings, the seed and the input. Two results with the same fingerprint come from the same computation ([The estimation](../model/estimation.md#determinism-and-provenance)).

Each co-cluster holds a vote rate, the share of its shown cells that carry a vote, and the shares of its votes over the levels ([The response models](../model/response-models.md)). The memberships of a single-membership result are a soft reading of its arrangement, not probabilities of error, and the result carries no uncertainty ([Reading the results](../model/reading-results.md)).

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

Reading `absent.value` raises {py:class}`~civiqhub_selene.errors.UnavailableError`: test `is_available` first. A co-clustering of $Q$ groups and $L$ blocks exists only on a matrix with at least one vote, at least $\max(2, Q)$ voters with a vote and at least $\max(2, L)$ items with a vote ([The data](../model/data.md#when-a-result-exists)).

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

The start is a setting of the model: it enters the provenance of the result. {py:func}`~civiqhub_selene.blocks.spectral.spectral_embedding` gives the embedding itself, to read its spectrum before choosing the numbers of groups and blocks ([The starts](../model/initialization.md#the-spectral-start)).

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

`role_changes()` counts the voters by the group they follow on block 0 (rows) and on block 1 (columns): off the diagonal, a voter changes role from one block to the other. The model computes the likelihood of the votes exactly, over every choice of a group per block, with Dirichlet priors on the memberships ([The mixed-membership model](../model/mixed-membership.md)).

## Choose the numbers of groups and blocks

No function chooses them for you. Each result reports the quantities that compare one shape with another: the integrated completed likelihood of a single-membership result, and the log-likelihood of held-out votes for both models. [Choosing the shape](../model/choosing-the-shape.md) defines them and runs the comparison.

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

The [examples](../examples.md) run the whole inference, from a CSV file to the figures.
