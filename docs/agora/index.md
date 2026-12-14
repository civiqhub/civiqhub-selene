# L’Agora

*AGORA: Agora Gathers Opinions to Rule on Amendments.* The name is a recursive acronym: the Agora gathers the opinions of a group on each proposal and reads, under a rule the group chose ({py:class}`~civiqhub_selene.ordinal.VerdictRule`), whether to adopt, reject or debate it.

A consultation asks many people what they think of many proposals. For each proposal, a group that has to decide needs three answers: **does the group agree**, and if it does, for or against; **if it does not**, how deep the split is; and **how sure** these answers are with the votes at hand. The Agora gives the three at once, as one point per proposal.

It serves two purposes:

- **Deciding together.** The proposals fall into three piles: *to adopt*, *to reject*, and *to debate*. A group that has little time spends it where the votes say it is divided, and does not reopen what it already agrees on.
- **Seeing itself.** The Agora shows a group where it agrees, where it is split, and what it does not know yet, without exposing anyone: it reads the counts of votes of each proposal, never who voted what.

A verdict is a reading of the votes, not a decision: the engine sorts, the group decides. Every number on this page is computed by the engine, on synthetic votes.

```{raw} html
<figure class="selene-figure selene-figure--narrow">
  <img class="only-light" src="../_static/agora/agora-light.svg" alt="A triangle standing on its base. To debate at the top, to reject at the bottom left, to adopt at the bottom right. Twelve proposals are placed in it: three high up in the debate region, two on the left in the reject region, three on the right in the adopt region, one in the middle of the base, and three drawn as dashed circles because their verdict is uncertain.">
  <img class="only-dark" src="../_static/agora/agora-dark.svg" alt="A triangle standing on its base. To debate at the top, to reject at the bottom left, to adopt at the bottom right. Twelve proposals are placed in it: three high up in the debate region, two on the left in the reject region, three on the right in the adopt region, one in the middle of the base, and three drawn as dashed circles because their verdict is uncertain.">
  <figcaption>Twelve proposals of a synthetic consultation, placed by <code>Agora</code> with its default settings. The tinted regions are the verdicts of the default rule; a dashed circle is a proposal whose verdict is not sure enough to be called.</figcaption>
</figure>
```

## Read the Agora

Each proposal gets three weights that sum to one: *reject*, *debate* and *adopt*. They place it in the Agora, a triangle that stands on its base.

- **The height is the dissensus.** A proposal at the top splits the group into two equal camps at the ends of the scale. A proposal on the base has a consensus.
- **The base is the agreement scale.** Along the base, from left to right, sit the five unanimities, from everyone at $-2$ (strongly disagree) to everyone at $+2$ (strongly agree). The left corner is *to reject*, the right corner *to adopt*.
- **The middle of the base is indifference.** When everyone answers $0$, the group agrees that it does not care: that is a consensus too, neither for nor against.

```{raw} html
<figure class="selene-figure">
  <img class="only-light" src="../_static/agora/gallery-light.svg" alt="Six histograms of votes on the scale from -2 to +2, each with its place in a small triangle. Everyone for: bottom right corner, adopt. Leaning for: right side, low, adopt. Everyone against: bottom left corner, reject. Two camps at -2 and +2: the top, debate. Spread out evenly: high in the middle, debate. Everyone neutral: middle of the base, indifferent.">
  <img class="only-dark" src="../_static/agora/gallery-dark.svg" alt="Six histograms of votes on the scale from -2 to +2, each with its place in a small triangle. Everyone for: bottom right corner, adopt. Leaning for: right side, low, adopt. Everyone against: bottom left corner, reject. Two camps at -2 and +2: the top, debate. Spread out evenly: high in the middle, debate. Everyone neutral: middle of the base, indifferent.">
  <figcaption>Six histograms of votes and the place <code>place</code> gives each of them. The verdict under each triangle is the one of the default rule.</figcaption>
</figure>
```

The height comes from Leik's ordinal transport metric, the share of the scale the votes would have to travel to agree: [Mesurer le dissensus](dissensus.md) says why this one, and what the other candidates would have done.

## Place the proposals of a consultation

{py:class}`~civiqhub_selene.ordinal.Histograms` holds the counts of votes of each proposal, named by an identifier. {py:class}`~civiqhub_selene.ordinal.Agora` places each one, reads its verdict and says how sure that verdict is. The tests of the repository run every Python block of this page and compare what it prints with the output shown.

```python
from civiqhub_selene.ordinal import Histograms, Agora, VoteCounts

consultation = Histograms(
    [
        VoteCounts((2, 3, 6, 25, 44), name="bike lanes"),
        VoteCounts((40, 22, 6, 4, 3), name="parking fee"),
        VoteCounts((30, 11, 5, 9, 25), name="tower block"),
        VoteCounts((3, 5, 31, 6, 4), name="market hall"),
        VoteCounts((1, 0, 3, 6, 5), name="tree plan"),
        VoteCounts((2, 1, 3, 2, 1), name="bus fares"),
    ]
)
result = Agora(min_votes=10).estimate(consultation, seed=20261203)
print(result.value)
for item in result.value.items:
    reject, debate, adopt = (float(w) for w in item.weights.as_tuple())
    print(
        f"{item.name:<12} {item.votes:>3} votes  "
        f"reject {reject:.2f}  debate {debate:.2f}  adopt {adopt:.2f}  "
        f"{item.verdict:<11} certainty {item.certainty:.0%}  -> {item.call}"
    )
```

```text
AgoraVerdicts(6 items: debate 1, adopt 1, reject 1, indifferent 1, uncertain 1, waiting 1)
bike lanes    80 votes  reject 0.00  debate 0.12  adopt 0.88  adopt       certainty 100%  -> adopt
parking fee   75 votes  reject 0.82  debate 0.18  adopt 0.00  reject      certainty 99%  -> reject
tower block   80 votes  reject 0.16  debate 0.75  adopt 0.09  debate      certainty 100%  -> debate
market hall   49 votes  reject 0.37  debate 0.22  adopt 0.40  indifferent certainty 97%  -> indifferent
tree plan     15 votes  reject 0.08  debate 0.27  adopt 0.65  adopt       certainty 74%  -> uncertain
bus fares      9 votes  reject 0.31  debate 0.44  adopt 0.25  debate      certainty 62%  -> waiting
```

Each line reads as a sentence:

- **bike lanes** is adopted: almost all the weight is on *adopt*, and every posterior draw agrees.
- **tower block** is to debate: 30 votes at $-2$ and 25 at $+2$ put three quarters of its weight on *debate*.
- **market hall** is indifferent: most votes are at $0$, so its polarity, *adopt* minus *reject*, stays inside the neutral band.
- **tree plan** leans towards *adopt*, but with 15 votes only 74 % of the posterior draws agree: the call is *uncertain* rather than a verdict.
- **bus fares** has 9 votes, fewer than the 10 the computation requires: it is *waiting*, whatever its position.

The *call* is what an interface shows: a verdict when it is sure enough, *uncertain* when it is not, *waiting* when there are too few votes. [Règle, certitude et échelles](settings.md) says how each setting changes it.

## From votes to a call

```mermaid
flowchart LR
  counts["Counts of votes<br/>N₁ … N_K"] --> shares["Shares above<br/>each threshold"]
  shares --> leik["Leik weights<br/>reject · debate · adopt"]
  leik --> place["Straightened<br/>place"]
  place --> rule["Rule τ, δ<br/>verdict"]
  counts --> posterior["Posterior draws<br/>Dirichlet(N + ½)"]
  posterior --> certainty["Certainty<br/>share of draws that agree"]
  rule --> call["Call<br/>verdict · uncertain · waiting"]
  certainty --> call
```

The position is exact: the weights are fractions computed from the counts, with no randomness. Only the certainty is drawn, from a generator seeded by the seed of the computation and the name of the proposal, so that the same votes always give the same result. [The ordinal family](../model/ordinal.md#the-agora) writes every step as a formula and cites the code that computes it.

## What exists and what is to come

As of the development branch (`develop`), contract 1.4.1 of the service:

| | In the engine | Not yet |
| --- | --- | --- |
| Position | {py:func}`~civiqhub_selene.ordinal.place`: Leik's weights, averaged over the thresholds of the scale, then straightened onto the whole triangle | A projection by camps (against, neutral, for) is studied as an alternative to the straightening. It would keep every point reachable but lose the intensity of agreement. The choice between the two is not settled |
| Verdict | {py:class}`~civiqhub_selene.ordinal.VerdictRule`, two thresholds with fixed defaults: $\tau = 0.40$, $\delta = 0.15$ | Choosing the thresholds from the data of a consultation (auto-configuration) is studied and not part of the engine |
| Certainty | The share of posterior draws, Dirichlet with Jeffreys' prior, that give the same verdict; *uncertain* under 80 % | — |
| Scales | Any scale of $K \geq 2$ ordered levels, with {py:class}`~civiqhub_selene.ordinal.LevelCounts` | — |
| Service | The kind `regime.histogram` of the [service](../service.md#the-kind-regimehistogram), on histograms only | — |
| Other measures | Leik's dispersion only | Gini and the variance appear in [Mesurer le dissensus](dissensus.md) as comparisons; no function of the engine computes them |
| Over time | One snapshot of the votes | How a proposal moves in the Agora as votes arrive |

## What the Agora does not say

- **It reads histograms only.** Two groups that split the same way on a proposal give the same point, whoever they are. Who agrees with whom across proposals is the subject of [co-clustering](../model/index.md).
- **It knows no individual.** A proposal is its counts of votes; the result holds no voter and no individual vote.
- **It decides nothing.** A verdict says where the votes stand under a rule a group chose. A proposal *to debate* is not a failure: it is where the group has something to talk about.

```{toctree}
:hidden:

Mesurer le dissensus <dissensus>
Règle, certitude et échelles <settings>
Formules </model/ordinal>
```
