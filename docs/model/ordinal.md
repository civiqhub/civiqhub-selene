# The ordinal family

Checked against the code of `develop` at commit `c29d115`.

## In plain words

The ordinal family reads the votes on one item, or on one co-cluster, as five numbers: how many votes each score of the agreement scale received. It needs the standard library only. What it computes from these numbers are exact fractions, so that an equality written on paper is an equality in the code. The counts hold neither the identity of the voters nor the abstentions.

## Model

### The five counts

The family has one scale of five scores, {py:data}`~civiqhub_selene.ordinal.SCORES`: from $-2$ (strongly disagree) to $+2$ (strongly agree), $0$ being the neutral answer. As on the other pages, the level $k$ of a score is its rank, from $1$ to $5$, and the score of the level $k$ is $k - 3$.

{py:class}`~civiqhub_selene.ordinal.VoteCounts` holds the numbers of votes at each level, $N_1, \dots, N_5$ ({py:attr}`~civiqhub_selene.ordinal.VoteCounts.counts`), and their sum, the number of votes $n$ ({py:attr}`~civiqhub_selene.ordinal.VoteCounts.total`):

$$
n = \sum_{k=1}^{5} N_k.
$$

Any five integers that are not negative are counts, five zeros included; a boolean or a float is refused. The {py:attr}`~civiqhub_selene.ordinal.VoteCounts.name` says what was counted; the engine never interprets it.

### The shares

When $n \geq 1$, the share of the votes at the level $k$ is

$$
f_k = \frac{N_k}{n}, \qquad k = 1, \dots, 5,
$$ (eq-ordinal-shares)

and the share of the votes at the level $k$ or below is

$$
f_{\leq k} = \sum_{h=1}^{k} f_h = \frac{1}{n} \sum_{h=1}^{k} N_h, \qquad k = 1, \dots, 4.
$$ (eq-ordinal-cumulative)

{py:attr}`~civiqhub_selene.ordinal.VoteCounts.shares` returns the five $f_k$ and {py:attr}`~civiqhub_selene.ordinal.VoteCounts.cumulative_shares` the four $f_{\leq k}$; the fifth would always be $1$. Both are exact fractions (`fractions.Fraction`): the shares sum to exactly $1$, and two shares that are equal on paper compare equal in the code.

Without any vote, $n = 0$, the shares are not defined. Both properties then raise {py:class}`~civiqhub_selene.errors.InvalidInputError` rather than return a value: the absence of votes is not a distribution.

### Changing the counts

The counts never change in place. {py:meth}`~civiqhub_selene.ordinal.VoteCounts.with_vote` returns new counts with one more vote at a score, and {py:meth}`~civiqhub_selene.ordinal.VoteCounts.without_vote` with one vote fewer, refused when there is no vote at that score: one $N_k$ changes by one, and the shares follow from the new counts. {py:meth}`~civiqhub_selene.ordinal.VoteCounts.from_scores` counts a series of scores. Indexing by a score, such as `votes[2]`, reads one count. {py:meth}`~civiqhub_selene.ordinal.VoteCounts.fingerprint` identifies the counts and their name.

### The votes of a co-cluster

{py:meth}`~civiqhub_selene.blocks.GroupedVotes.vote_counts` turns the votes of the co-cluster $(q, l)$ into five counts: $N_k = N_{qlk}$, counted without survey weights, as {eq}`eq-data-counts` writes them ([The data](data.md#the-votes-of-a-group-on-a-block)). The matrix must have one scale, of five scores: a matrix whose items are on several scales is refused with {py:class}`~civiqhub_selene.errors.InvalidInputError`, as every reading of one scale ([The data: items on different scales](data.md#items-on-different-scales)). The counts follow the ranks: the count of the $k$-th score of the scale of the matrix becomes the count of the score $k - 3$ of {py:data}`~civiqhub_selene.ordinal.SCORES`, whatever the scores of the matrix are.

The counts leave out the abstentions of the co-cluster, $N_{ql0}$: they know nothing of its vote rate $\nu_{ql}$. They are named after the co-cluster, with the indices of the code, which start at $0$.

### The Agora

The Agora (a recursive acronym: *Agora Gathers Opinions to Rule on Amendments*) places one item between three corners: *reject* (everyone against), *debate* (two equal opposite camps) and *adopt* (everyone for). It reads the counts only. For each of the four thresholds $c$ of the scale, the share of the votes above it is

$$
a_c = 1 - f_{\leq c}, \qquad c = 1, \dots, 4.
$$ (eq-ordinal-above)

At each threshold, the votes on the minority side and as many on the majority side are in debate, $2 \min(a_c, 1 - a_c)$; the rest, $|2 a_c - 1|$, goes to the camp of the majority. Averaged over the four thresholds, this gives three weights that sum to one:

$$
w_{\mathrm{d}} = \frac{1}{4} \sum_{c=1}^{4} 2 \min(a_c, 1 - a_c), \quad
w_{\mathrm{a}} = \frac{1}{4} \sum_{a_c > 1/2} (2 a_c - 1), \quad
w_{\mathrm{r}} = \frac{1}{4} \sum_{a_c \leq 1/2} (1 - 2 a_c).
$$ (eq-ordinal-leik-weights)

The Agora reads a scale of any number $K \geq 2$ of ordered levels too: {py:class}`~civiqhub_selene.ordinal.LevelCounts` holds the counts $N_1, \dots, N_K$, from the strongest disagreement to the strongest agreement, and the sums and the means above run over its $K - 1$ thresholds, with $\frac{1}{K-1}$ in place of $\frac{1}{4}$. With five levels, {py:class}`~civiqhub_selene.ordinal.LevelCounts` and {py:class}`~civiqhub_selene.ordinal.VoteCounts` give the same place, exactly.

The debate weight $w_{\mathrm{d}}$ is Leik's ordinal dispersion $d$, the ordinal transport metric of Leik ({py:func}`~civiqhub_selene.ordinal.verdicts.leik_dispersion`), and $w_{\mathrm{a}} - w_{\mathrm{r}} = 2t - 1$, where $t = \frac{1}{4} \sum_c a_c$ is the mean level scaled to $[0, 1]$ ({py:func}`~civiqhub_selene.ordinal.verdicts.mean_position`). With five levels these weights never reach four notches of the consensus edge, between two adjacent unanimities: a quarter of the triangle. {py:func}`~civiqhub_selene.ordinal.verdicts.straighten` maps the reachable region onto the whole triangle, affinely on each of six triangles of a fan around the point of pure debate. It keeps each unanimity at its place on the consensus edge, sends the outer splits (half at $-2$ and half at $-1$, half at $+1$ and half at $+2$) to the corners, and keeps the side of the polarity. On $K$ levels the fan has $2(K-1)$ triangles: around the point of pure debate, the chain of the $2K - 3$ reachable points of the consensus edge, the unanimities at $\frac{k}{2(K-1)}$ for $k$ even and the notches between them at height $\frac{1}{K-1}$ for $k$ odd; the first and the last notch go to the corners, every other point keeps its place on the edge. Two levels reach the whole triangle already and are not moved. {py:func}`~civiqhub_selene.ordinal.place` returns the straightened weights, exact fractions.

A {py:class}`~civiqhub_selene.ordinal.VerdictRule` reads the verdict of a position with two thresholds, the debate threshold $\tau_{\mathrm{v}}$ and the neutral band $\delta_{\mathrm{v}}$:

$$
\text{verdict} =
\begin{cases}
\text{debate} & \text{if } w_{\mathrm{d}} \geq \tau_{\mathrm{v}}, \\
\text{indifferent} & \text{else if } |w_{\mathrm{a}} - w_{\mathrm{r}}| < \delta_{\mathrm{v}}, \\
\text{adopt} & \text{else if } w_{\mathrm{a}} > w_{\mathrm{r}}, \\
\text{reject} & \text{otherwise.}
\end{cases}
$$ (eq-ordinal-verdict)

The certainty of a verdict is the share of positions drawn from the posterior of the shares that get the same verdict. The posterior is the Dirichlet distribution with Jeffreys' prior,

$$
(f_1, \dots, f_5) \sim \operatorname{Dirichlet}\left(N_1 + \tfrac{1}{2}, \dots, N_5 + \tfrac{1}{2}\right),
$$ (eq-ordinal-posterior)

drawn by {py:func}`~civiqhub_selene.ordinal.verdicts.posterior_weights`. {py:class}`~civiqhub_selene.ordinal.Agora` does this for every item of {py:class}`~civiqhub_selene.ordinal.Histograms`: an item is called by its verdict when the certainty reaches $\gamma_{\mathrm{v}}$, *uncertain* below it, and *waiting* when it has no vote or fewer votes than required. The generator of each item is seeded by the seed of the computation and the name of the item, so the result does not depend on the order of the items.

## An example

Counts written by hand, for one item:

```python
from fractions import Fraction

from civiqhub_selene.errors import InvalidInputError
from civiqhub_selene.ordinal import SCORES, VoteCounts

votes = VoteCounts((3, 1, 0, 4, 2), name="item 7")
print(SCORES, votes.total, votes[1])
print([str(share) for share in votes.shares])
print([str(share) for share in votes.cumulative_shares])
print(sum(votes.shares) == 1, votes.cumulative_shares[2] == Fraction(2, 5))
print(votes.with_vote(0).counts, VoteCounts.from_scores([2, -2, 2, 0]).counts)
try:
    VoteCounts((0, 0, 0, 0, 0)).shares
except InvalidInputError as error:
    print(error)
```

```text
(-2, -1, 0, 1, 2) 10 4
['3/10', '1/10', '0', '2/5', '1/5']
['3/10', '2/5', '2/5', '4/5']
True True
(3, 1, 1, 4, 2) (1, 0, 1, 0, 2)
shares are undefined without a vote: VoteCounts(0, 0, 0, 0, 0; 0 votes)
```

A matrix written by hand, on a scale of the scores $1$ to $5$, read through two groups of voters and a single block of items. The voter `"cy"` did not vote on `"q2"`: the cell is an abstention.

```python
from civiqhub_selene.blocks import OrdinalScale, Partition, VoteMatrix

matrix = VoteMatrix.from_records(
    [("ana", "q1", 5), ("ana", "q2", 4), ("ben", "q1", 1), ("ben", "q2", 5), ("cy", "q1", 5)],
    scale=OrdinalScale((1, 2, 3, 4, 5)),
)
groups = Partition.from_voter_labels(matrix.voters, [0, 1, 0])
grouped = matrix.group_by(groups)
counts = grouped.vote_counts(0, 0)
print(counts.name, counts.counts, counts[2], counts.total)
print(grouped.counts()[0, 0].tolist())
```

```text
group 0 x block 0 (0, 0, 0, 1, 2) 2 3
[1.0, 0.0, 0.0, 0.0, 1.0, 2.0]
```

The two votes at the score $5$ of the matrix are counted at the score $+2$. The co-cluster has four shown cells and one abstention; its five counts hold its three votes only.

## What the code does exactly

| Formula or rule | Code |
| --- | --- |
| The five scores | {py:data}`~civiqhub_selene.ordinal.SCORES`, `src/civiqhub_selene/ordinal/counts.py:20` |
| Counts, five integers that are not negative | `VoteCounts.__post_init__`, `ordinal/counts.py:57-78` |
| $n$ | `total`, `ordinal/counts.py:96-99` |
| {eq}`eq-ordinal-shares` | `shares`, `ordinal/counts.py:101-110` |
| {eq}`eq-ordinal-cumulative` | `cumulative_shares`, `ordinal/counts.py:112-126` |
| No share without a vote | `_positive_total`, `ordinal/counts.py:151-155` |
| `from_scores`, `with_vote`, `without_vote`, indexing | `ordinal/counts.py:80-94`, `:128-140`, `:146-149` |
| Fingerprint of the counts and the name | `ordinal/counts.py:142-144` |
| Counts of a co-cluster, by rank, one scale of five scores only | `GroupedVotes.vote_counts`, `src/civiqhub_selene/blocks/data.py:1282-1303` |
| {eq}`eq-ordinal-above`, {eq}`eq-ordinal-leik-weights` | `_above`, `_leik`, `leik_weights`, `src/civiqhub_selene/ordinal/verdicts.py` |
| Counts on $K$ levels, $K \geq 2$ | `LevelCounts`, `ordinal/verdicts.py` |
| The straightening | `straighten`, `ordinal/verdicts.py`, with the fan `_TOP` and `_fan(levels)` (the chain and its edge targets) |
| {eq}`eq-ordinal-verdict` | `VerdictRule.classify`, `ordinal/verdicts.py` |
| {eq}`eq-ordinal-posterior`, the certainty and the call | `posterior_weights`, `Agora._item`, `ordinal/verdicts.py` |

## Limits

- The shares and the co-clusters read a scale of five scores only; the Agora reads any number of ordered levels from two, and only their order: two scales of three levels with other scores give the same place.
- The Agora reads histograms only: it cannot tell two camps that the counts superpose, and it has no trajectory of the votes.
- The counts hold no abstention and no vote rate; a co-cluster gives them without survey weights.
- Without any vote, the shares are not defined.

## References

The quantities of this page are defined by the code. See [References](references.md) for the works the section cites.
