# SELENE

SELENE reads the votes of a consultation: where a group agrees, where it splits, and who agrees with whom, on what. `civiqhub-selene` is its open-source Python library, the scientific engine of [CiviqHub](https://civiqhub.com): deterministic computations on explicit inputs, with no network access and no CiviqHub account.

```bash
pip install civiqhub-selene
```

## What it does

```{raw} html
<div class="civiqhub-cards civiqhub-cards--three">
  <a class="civiqhub-card" href="agora/index.html">
    <div class="civiqhub-card-banner civiqhub-card-banner--figure">
      <img class="only-light" src="_static/home/agora-light.svg" alt="A triangle with to debate at the top, to reject at the bottom left and to adopt at the bottom right, and twelve proposals placed in it.">
      <img class="only-dark" src="_static/home/agora-dark.svg" alt="A triangle with to debate at the top, to reject at the bottom left and to adopt at the bottom right, and twelve proposals placed in it.">
    </div>
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">The Agora</span>
      <p>Reads each proposal on its own: adopt, reject or debate, and how sure that verdict is with the votes at hand.</p>
    </div>
  </a>
  <a class="civiqhub-card" href="coclustering/run.html">
    <div class="civiqhub-card-banner civiqhub-card-banner--figure">
      <img class="only-light" src="_static/home/coclustering-light.svg" alt="A matrix of votes in a scattered order, then the same matrix sorted into three groups of voters and two blocks of proposals, where the votes form plain rectangles.">
      <img class="only-dark" src="_static/home/coclustering-dark.svg" alt="A matrix of votes in a scattered order, then the same matrix sorted into three groups of voters and two blocks of proposals, where the votes form plain rectangles.">
    </div>
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">Co-clustering</span>
      <p>Reads the whole matrix of votes: groups of voters and blocks of proposals that vote alike.</p>
    </div>
  </a>
  <a class="civiqhub-card" href="service.html">
    <div class="civiqhub-card-banner civiqhub-card-banner--figure">
      <img class="only-light" src="_static/home/service-light.svg" alt="Votes go to the service or to the MCP server, which return a result and its provenance.">
      <img class="only-dark" src="_static/home/service-dark.svg" alt="Votes go to the service or to the MCP server, which return a result and its provenance.">
    </div>
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">In production</span>
      <p>The same computations behind an HTTP service or an MCP server, for a backend or an agent.</p>
    </div>
  </a>
</div>
```

## Try it

Each count below lists the votes of a proposal at −2, −1, 0, +1 and +2, from strong disagreement to strong agreement. The Agora reads each proposal and says what the votes call for:

```python
from civiqhub_selene.ordinal import Agora, Histograms, VoteCounts

proposals = Histograms(
    [
        VoteCounts((1, 2, 4, 20, 33), name="widen the pavement"),
        VoteCounts((25, 3, 2, 4, 26), name="close the street"),
        VoteCounts((30, 15, 6, 2, 1), name="remove the benches"),
    ]
)
for item in Agora().estimate(proposals, seed=0).value.items:
    print(f"{item.name:<20} {item.call}")
```

```text
widen the pavement   adopt
close the street     debate
remove the benches   reject
```

[Install and first steps](getting-started.md) goes on to a first co-clustering.

## What every result carries

- **A value, or an explained absence.** When there is nothing to compute, a method returns a result that says why, never a default.
- **Its provenance.** The method, its settings, the seed and a fingerprint of the input let anyone compute it again.
- **No individual vote.** A result describes a group: no result exposes how one person voted.
- **Nothing from the network.** The library reads only what it is given and works without a CiviqHub account.

## Where to go next

```{raw} html
<div class="civiqhub-cards civiqhub-cards--three">
  <a class="civiqhub-card civiqhub-card--plain" href="getting-started.html">
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">Install and first steps</span>
      <p>Install the library and run the Agora and a co-clustering on synthetic votes.</p>
    </div>
  </a>
  <a class="civiqhub-card civiqhub-card--plain" href="examples.html">
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">Examples</span>
      <p>Notebooks that go from a CSV file to the figures, from end to end.</p>
    </div>
  </a>
  <a class="civiqhub-card civiqhub-card--plain" href="reference/index.html">
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">API reference</span>
      <p>Every public name, generated from the docstrings of the code.</p>
    </div>
  </a>
</div>
```

SELENE is released under the [Apache License 2.0](https://github.com/civiqhub/civiqhub-selene/blob/develop/LICENSE). Its code, its issues and the way to contribute are on [GitHub](https://github.com/civiqhub/civiqhub-selene).

```{toctree}
:hidden:
:caption: Get started

Overview <self>
Install and first steps <getting-started>
Examples <examples>
```

```{toctree}
:hidden:
:caption: Guides

Use the Agora <agora/index>
Load votes <coclustering/load-votes>
Run a co-clustering <coclustering/run>
Service and MCP server <service>
```

```{toctree}
:hidden:
:caption: Methods

Measuring dissensus <agora/dissensus>
Block models <model/index>
Notation and references <model/notation>
```

```{toctree}
:hidden:
:caption: Reference

API <reference/index>
Changelog <changelog>
Architecture and contributing <architecture>
```
