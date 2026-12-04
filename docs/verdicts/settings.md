# Règle, certitude et échelles

The position of a proposal in the [triangle of verdicts](index.md) depends on its votes only. Its verdict depends on a rule, and whether the verdict is shown depends on how sure it is. This page goes through each setting, the scales the triangle reads, and how the service runs the computation. The tests of the repository run every Python block of this page and compare what it prints with the output shown. The data are synthetic.

## The rule: two thresholds

{py:class}`~civiqhub_selene.ordinal.VerdictRule` reads one verdict from the three weights of a position, in this order:

1. **To debate** when the debate weight reaches the debate threshold $\tau$ (`debate_threshold`, $0.40$ by default): the horizontal line of the triangle.
2. Otherwise, **indifferent** when the polarity, *adopt* minus *reject*, is within the neutral band $\pm\delta$ (`neutral_band`, $0.15$ by default): the vertical band around the middle of the base.
3. Otherwise, **to adopt** when the polarity is positive, **to reject** when it is negative.

Because the polarity is the horizontal position in the triangle and the debate weight its height, the four regions are a horizontal cut and a vertical band, as on the [first figure](index.md). Changing a threshold moves a line; it never moves a proposal:

```python
from civiqhub_selene.ordinal import VerdictRule, VoteCounts, place

weights = place(VoteCounts((0, 2, 7, 6, 5)))
print([round(float(w), 2) for w in weights.as_tuple()], round(float(weights.polarity), 2))
for rule in (VerdictRule(), VerdictRule(debate_threshold=0.30), VerdictRule(neutral_band=0.40)):
    print(rule.debate_threshold, rule.neutral_band, rule.classify(weights))
```

```text
[0.12, 0.37, 0.51] 0.38
0.4 0.15 adopt
0.3 0.15 debate
0.4 0.4 indifferent
```

The same proposal is adopted under the default rule, debated by a group that wants to discuss anything with a dissensus of $0.30$ or more, and indifferent to a group that asks for a polarity of $0.40$ before it acts. The thresholds are a choice of the group, made before the votes are read, and shown with the result. Their defaults are fixed values; choosing them from the votes of a consultation is studied and not part of the engine.

## The certainty: how many votes are enough

A position computed from 15 votes is less sure than the same position computed from 150. {py:class}`~civiqhub_selene.ordinal.VerdictTriangle` measures it: it draws `draws` plausible histograms (400 by default) from the posterior of the shares given the votes, a Dirichlet distribution with Jeffreys' prior, $\operatorname{Dirichlet}(N_1 + \frac12, \dots, N_K + \frac12)$, places each of them, and counts the share that get the verdict of the position. That share is the **certainty**.

```{raw} html
<figure class="selene-figure">
  <img class="only-light" src="../_static/verdicts/certainty-light.svg" alt="Two triangles with the same proposal, its votes in the same proportions. On the left, 15 votes: the cloud of posterior draws is wide and crosses into the debate region; certainty 67 %, called uncertain. On the right, 150 votes: the cloud is tight, mostly in the adopt region; certainty 81 %, called adopt.">
  <img class="only-dark" src="../_static/verdicts/certainty-dark.svg" alt="Two triangles with the same proposal, its votes in the same proportions. On the left, 15 votes: the cloud of posterior draws is wide and crosses into the debate region; certainty 67 %, called uncertain. On the right, 150 votes: the cloud is tight, mostly in the adopt region; certainty 81 %, called adopt.">
  <figcaption>One proposal, votes in the proportions 1, 1, 3, 6, 4 from −2 to +2, with 15 votes (left) and 150 (right). Each small dot is a posterior draw, coloured by its verdict; the black dot is the position. Computed by <code>VerdictTriangle</code>.</figcaption>
</figure>
```

The certainty turns a verdict into a **call**, what an interface shows:

| Call | When | Setting |
| --- | --- | --- |
| The verdict | The certainty reaches the threshold | `certainty`, $0.80$ by default |
| *uncertain* | The certainty is below it | |
| *waiting* | The proposal has no vote, or fewer than required | `min_votes`, $0$ by default |

Jeffreys' prior adds half a vote to every level, so a level without any vote can still move in the draws: with few votes, the certainty stays honest instead of claiming that what nobody chose is impossible. The draws of a proposal come from a generator seeded by the seed of the computation and the name of the proposal: the same votes, settings and seed give the same certainty, whatever the other proposals and their order. `kept_samples` posterior positions per proposal (48 by default) come back with the result, to draw the spread as on the figure.

## Scales of any length

A question may take yes or no, four answers, the five scores of the agreement scale, or seven levels. {py:class}`~civiqhub_selene.ordinal.LevelCounts` holds the counts of a scale of $K \geq 2$ ordered levels, from the strongest disagreement to the strongest agreement. Only the order of the levels is read, never a number attached to them.

```python
from civiqhub_selene.ordinal import LevelCounts

items = [
    LevelCounts((1, 3), name="yes / no"),
    LevelCounts((2, 3, 9, 6), name="four levels"),
    VoteCounts((2, 3, 4, 9, 6), name="agreement scale"),
    LevelCounts((2, 3, 4, 9, 6), name="five levels"),
    LevelCounts((1, 1, 2, 3, 4, 7, 6), name="seven levels"),
]
for votes in items:
    weights = place(votes)
    print(
        f"{votes.name:<16} K={len(votes.counts)}  " + "  ".join(str(w) for w in weights.as_tuple())
    )
```

```text
yes / no         K=2  0  1/2  1/2
four levels      K=4  2/15  7/20  31/60
agreement scale  K=5  1/8  4/9  31/72
five levels      K=5  1/8  4/9  31/72
seven levels     K=7  1/12  5/12  1/2
```

On five levels, {py:class}`~civiqhub_selene.ordinal.VoteCounts` and {py:class}`~civiqhub_selene.ordinal.LevelCounts` give exactly the same position. On two levels, every histogram already lies on a side of the triangle, and the position is not straightened. One {py:class}`~civiqhub_selene.ordinal.Histograms` may mix proposals on different scales: each is placed on its own.

## Through the service

The [computation service](../service.md#the-kind-regimehistogram) runs the triangle as the job kind `regime.histogram`, since contract 1.3.0. A submission holds, for each proposal at one revision, its counts of votes: on the five scores from $-2$ to $+2$ (payload schema 1), or on the $K$ levels of its declared scale, from 2 to 11 (payload schema 2, since contract 1.4.0). It holds no voter and no individual vote. The settings of the submission are those of this page, with the same defaults, and the result gives, for each proposal, its position, verdict, certainty, the share of draws per verdict, its call and the first posterior positions.
