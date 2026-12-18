# Install and first steps

This page installs the library, then runs its two methods on small examples: the Agora on three proposals, and a first co-clustering on synthetic votes. The tests of the repository run every Python block of this page and compare what it prints with the output shown.

## Install

```bash
pip install civiqhub-selene
```

The core and the Agora use the standard library only. Co-clustering and its figures need more, behind optional extras:

| Install | For | Adds |
| --- | --- | --- |
| `pip install civiqhub-selene` | The Agora, and the contract every result follows | Nothing: the standard library only |
| `pip install "civiqhub-selene[blocks]"` | Co-clustering | NumPy |
| `pip install "civiqhub-selene[viz]"` | The graphs and figures of co-clustering results | NetworkX and Matplotlib, with NumPy |

To run what is not released yet, install the development branch:

```bash
pip install "civiqhub-selene[blocks] @ git+https://github.com/civiqhub/civiqhub-selene@develop"
```

The distribution is named `civiqhub-selene`; the package is imported as `civiqhub_selene`. Python 3.11 or later is required.

## Read each proposal: the Agora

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

{py:class}`~civiqhub_selene.ordinal.Agora` places each item of a consultation between *reject*, *debate* and *adopt*, reads its verdict and says how sure that verdict is:

```python
from civiqhub_selene.ordinal import Histograms, Agora

items = Histograms(
    [
        VoteCounts((1, 2, 4, 20, 33), name="widen the pavement"),
        VoteCounts((25, 3, 2, 4, 26), name="close the street"),
        VoteCounts((30, 15, 6, 2, 1), name="remove the benches"),
    ]
)
for item in Agora().estimate(items, seed=0).value.items:
    print(item.name, item.call, f"{item.certainty:.0%}")
```

```text
widen the pavement adopt 100%
close the street debate 100%
remove the benches reject 100%
```

[Use the Agora](agora/index.md) explains how to read the Agora and what each setting changes.

## Find groups: a first co-clustering

Co-clustering arranges voters in groups and items in blocks, so that the votes of one group on one block look alike. The pair of a group and a block is a co-cluster. It needs the `blocks` extra.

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

Group 1 votes +2 on block 1 and -2 on block 0; group 0 does the opposite. Three things hold for every method of the library:

- **The model is a value.** {py:class}`~civiqhub_selene.blocks.single.LatentBlockModel` is a frozen dataclass: its settings are its fields, and it reads nothing from the environment.
- **The seed is explicit.** The same votes, the same settings and the same seed give the same result.
- **The call is the same for every method.** {py:meth}`~civiqhub_selene.estimator.Estimator.estimate` is written once, for all estimators.

## Next

- [Load votes](coclustering/load-votes.md) builds a vote matrix from your own records or from a survey file.
- [Run a co-clustering](coclustering/run.md) reads a result, starts from a spectral arrangement, lets a voter follow several groups and draws the result.
- [Examples](examples.md) are notebooks that run both models from end to end.
- [How the models work](model/index.md) derives what each method computes, in one notation.
- The [API reference](reference/index.md) documents every public name.
