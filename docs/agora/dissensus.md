# Measuring dissensus

The height of a proposal in the [Agora](index.md) is a measure of dissensus: how far the votes are from a consensus. Several measures exist, and they do not agree. This page shows what the engine measures, why, and what the choice changes for a group that reads the result. The tests of the repository run every Python block of this page and compare what it prints with the output shown. The data are synthetic.

## Dissensus as a distance to the nearest consensus

Votes on an agreement scale are ordered: $+1$ is closer to $+2$ than to $-2$. A measure of dissensus that respects this order can be read as a cost: **how many steps on the scale the votes would have to move for everyone to agree**, on whichever level is cheapest to reach.

Leik's ordinal dispersion (Leik, 1966) is exactly that cost, scaled from $0$ to $1$. Because it prices a disagreement by the steps the votes must travel, these pages call it **Leik's ordinal transport metric**; the ordinal Gini below is the transport metric the engine does not use. For a scale of $K$ levels, with $a_c$ the share of the votes above the threshold $c$, the engine computes

$$
d = \frac{1}{K - 1} \sum_{c=1}^{K-1} 2 \min(a_c, 1 - a_c),
$$

which is $\frac{2}{K-1}$ times the least number of steps, per vote, that brings every vote to one level: the median. It is $0$ for a unanimity, at any level, and $1$ for two equal camps at the two ends of the scale. {py:func}`~civiqhub_selene.ordinal.verdicts.leik_dispersion` computes it as an exact fraction, and {py:func}`~civiqhub_selene.ordinal.verdicts.mean_position` gives the other coordinate, the mean level scaled to $[0, 1]$:

```python
from civiqhub_selene.ordinal import VoteCounts
from civiqhub_selene.ordinal.verdicts import leik_dispersion, mean_position

for counts in [
    (0, 0, 0, 0, 20),
    (0, 0, 20, 0, 0),
    (10, 0, 0, 0, 10),
    (4, 4, 4, 4, 4),
    (2, 0, 0, 0, 18),
]:
    votes = VoteCounts(counts)
    print(counts, "Leik", leik_dispersion(votes), " mean position", mean_position(votes))
```

```text
(0, 0, 0, 0, 20) Leik 0  mean position 1
(0, 0, 20, 0, 0) Leik 0  mean position 1/2
(10, 0, 0, 0, 10) Leik 1  mean position 1/2
(4, 4, 4, 4, 4) Leik 3/5  mean position 1/2
(2, 0, 0, 0, 18) Leik 1/5  mean position 9/10
```

Everyone at $+2$ and everyone at $0$ are both consensus: neither has any dissensus, and only the mean position tells them apart. The last line has 10 % of the votes at $-2$ against 90 % at $+2$: a dissensus of $1/5$, twice the size of the minority.

## Three candidates, three readings of a disagreement

Three measures were compared before the engine settled on Leik's. Each puts a different price on a disagreement.

| Measure | How it prices a disagreement | What it assumes | In the engine |
| --- | --- | --- | --- |
| **Variance** of the scores | The square of the distance to the mean | That the steps between levels are equal, which an ordinal scale does not say; a far extreme weighs much more than a near one | No |
| **Ordinal Gini** (the mean difference between two votes; the index of ordinal variation of Berry and Mielke, 1992, and Blair and Lacy, 2000) | $4 a (1 - a)$ at each threshold, a quadratic | That a small minority already makes a strong disagreement | No |
| **Leik** | $2 \min(a, 1 - a)$ at each threshold, linear | That a disagreement costs as many steps as the votes must move; the median is the reference | Yes |

The difference between Gini and Leik shows on a single threshold. With 10 % of the votes on one side, Leik counts a disagreement of 20 %, twice the minority; Gini counts 36 %:

```python
def leik(a):
    return 2 * min(a, 1 - a)


def gini(a):
    return 4 * a * (1 - a)


print(f"10 % against 90 %: Leik {leik(0.1):.2f}, Gini {gini(0.1):.2f}")
```

```text
10 % against 90 %: Leik 0.20, Gini 0.36
```

The two functions of this block are written here for the comparison only; the engine computes Leik's dispersion, never Gini's.

```{raw} html
<figure class="selene-figure selene-figure--narrow">
  <img class="only-light" src="../_static/agora/leik-gini-light.svg" alt="Two curves of the disagreement at one threshold against the share of votes above it. Leik is a tent, straight from 0 to 1 at one half and back to 0. Gini is a parabola above it. At a share of 10 %, Leik gives 20 % and Gini 36 %.">
  <img class="only-dark" src="../_static/agora/leik-gini-dark.svg" alt="Two curves of the disagreement at one threshold against the share of votes above it. Leik is a tent, straight from 0 to 1 at one half and back to 0. Gini is a parabola above it. At a share of 10 %, Leik gives 20 % and Gini 36 %.">
  <figcaption>The disagreement each measure counts at one threshold. Gini rises fast as soon as a minority appears; Leik counts a minority at twice its size, and no more.</figcaption>
</figure>
```

## What the choice changes for a consultation

A measure that inflates small minorities sends most proposals to *debate*, and an Agora where almost everything is to debate tells a group nothing. To see the effect, draw 2,000 histograms of 1,000 votes whose shares are uniformly spread over every possible distribution of the five levels, and count those whose dissensus reaches the default debate threshold, $0.40$:

```python
import random

from civiqhub_selene.ordinal import VerdictRule, place
from civiqhub_selene.ordinal.verdicts import leik_weights

generator = random.Random(20261203)


def random_counts(votes=1000):
    draws = [generator.gammavariate(1.0, 1.0) for _ in range(5)]
    counts = [int(votes * d / sum(draws)) for d in draws]
    counts[0] += votes - sum(counts)
    return VoteCounts(tuple(counts))


sample = [random_counts() for _ in range(2000)]
rule = VerdictRule()


def gini_dispersion(votes):
    above = [1 - share for share in votes.cumulative_shares]
    return sum(gini(a) for a in above) / len(above)


def share(test):
    return f"{sum(map(test, sample)) / len(sample):.0%}"


print("Gini dispersion >= 0.40 ", share(lambda v: gini_dispersion(v) >= 0.40))
print("Leik weights, debate    ", share(lambda v: rule.classify(leik_weights(v)) == "debate"))
print("place, debate           ", share(lambda v: rule.classify(place(v)) == "debate"))
```

```text
Gini dispersion >= 0.40  96%
Leik weights, debate     75%
place, debate            54%
```

With Gini, almost every random histogram would be *to debate*. Leik's raw weights already halve the excess, and the straightened position the engine uses, the next section, brings it down to about half. These shares describe histograms drawn at random, not real consultations: they show the bias of each measure, not how often a real group is divided.

## Every point of the triangle can be reached

Leik's weights have a geometric cost. Between two neighbouring unanimities, say everyone at $+1$ and everyone at $+2$, the dissensus can never be $0$: a histogram half at $+1$ and half at $+2$ is still a little divided. On a scale of $K$ levels, $K - 1$ notches of the base are never reached, a share $\frac{1}{K - 1}$ of the triangle: a quarter on the five-score scale.

```{raw} html
<figure class="selene-figure">
  <img class="only-light" src="../_static/agora/straightening-light.svg" alt="Two triangles filled with 3,000 random histograms. On the left, the Leik weights: four small triangles along the base, shaded, hold no point. On the right, after straightening, the points fill the whole triangle down to the base.">
  <img class="only-dark" src="../_static/agora/straightening-dark.svg" alt="Two triangles filled with 3,000 random histograms. On the left, the Leik weights: four small triangles along the base, shaded, hold no point. On the right, after straightening, the points fill the whole triangle down to the base.">
  <figcaption>3,000 random histograms of the five-score scale. Left: Leik's weights, from <code>leik_weights</code>, never enter the four shaded notches. Right: the straightened positions, from <code>place</code>, reach the whole triangle.</figcaption>
</figure>
```

{py:func}`~civiqhub_selene.ordinal.verdicts.straighten` maps the reachable region onto the whole triangle. The map is affine on each of $2(K-1)$ small triangles that fan out from the top, so it keeps the order of the polarity and of the dissensus, keeps each unanimity at its place on the base, and sends the two outer splits (half at $-2$ and half at $-1$, and its mirror) to the corners. {py:func}`~civiqhub_selene.ordinal.place` is the straightened position; [The ordinal family](../model/ordinal.md#the-agora) gives its formulas.

Straightening is one answer to the notches. Another, a projection on three camps (against, neutral, for), is under study: it reaches every point without a map, but places a vote at $+1$ and a vote at $+2$ at the same point. The engine implements the straightening; the choice between the two is not settled.

## Dissensus as a mirror

For a group, a high dissensus is information, not a defect of the vote. The Agora lets a group ask itself three questions, each answered by one reading of the same weights:

- **Where do we already agree?** The proposals near the base: their verdict can be acted on.
- **Where are we divided, and how deeply?** The proposals high in the Agora; the higher, the more evenly split. They are where a debate is worth its time.
- **What don't we know yet?** The proposals called *uncertain* or *waiting*: too few votes to say. Collecting more votes, not arguing, is the next step for them.

## References

- Leik, R. K. (1966). A measure of ordinal consensus. *Pacific Sociological Review*, 9(2), 85–90.
- Berry, K. J., and Mielke, P. W., Jr. (1992). Assessment of variation in ordinal data. *Perceptual and Motor Skills*, 74(1), 63–66.
- Blair, J., and Lacy, M. G. (2000). Statistics of ordinal variation. *Sociological Methods & Research*, 28(3), 251–280.

```{toctree}
:hidden:

Formulas of the Agora </model/ordinal>
```
