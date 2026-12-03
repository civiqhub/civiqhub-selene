# SELENE

SELENE is the open-source scientific engine of [CiviqHub](https://civiqhub.com) for analysing collective deliberation. `civiqhub-selene` is its Python library: deterministic computations on explicit inputs, with no network access and no dependency on CiviqHub services.

Its first use is to help a group **decide together** and **see itself**. For each proposal of a consultation, the [triangle of verdicts](verdicts/index.md) answers three questions from the counts of votes alone: does the group agree, for or against; if it is divided, how deeply; and how sure that reading is with the votes at hand.

```{raw} html
<figure class="selene-figure selene-figure--narrow">
  <img class="only-light" src="_static/verdicts/triangle-light.svg" alt="A triangle standing on its base, with to debate at the top, to reject at the bottom left and to adopt at the bottom right. Twelve proposals are placed in it, coloured by their verdict; three uncertain ones are dashed circles.">
  <img class="only-dark" src="_static/verdicts/triangle-dark.svg" alt="A triangle standing on its base, with to debate at the top, to reject at the bottom left and to adopt at the bottom right. Twelve proposals are placed in it, coloured by their verdict; three uncertain ones are dashed circles.">
  <figcaption>The triangle of verdicts: twelve proposals of a synthetic consultation, placed and called by the engine.</figcaption>
</figure>
```

A result describes a group and decides nothing. Every result carries its value or an explained absence, and the provenance that lets anyone compute it again. No result exposes how an individual voted.

## What the library holds

| Part | Holds | Needs |
| --- | --- | --- |
| [`civiqhub_selene.ordinal`](reference/civiqhub_selene.ordinal.md) | The ordinal reading of the votes on each item: its counts, Leik's dissensus, and the [triangle of verdicts](verdicts/index.md) with the certainty of each verdict | The standard library |
| [`civiqhub_selene.blocks`](reference/civiqhub_selene.blocks.md) | [Co-clustering](model/index.md): groups of voters and blocks of items that vote alike, with one group per voter or mixed memberships, from a random or a spectral start | NumPy, behind the `blocks` extra |
| [`civiqhub_selene.viz`](reference/civiqhub_selene.viz.md) | Co-clustering results as NetworkX graphs, and their figures | NetworkX and Matplotlib, behind the `viz` extra |
| [`civiqhub_selene`](reference/civiqhub_selene.md) | The contract every method shares: errors, results with their provenance, the base class of estimators, the registry, the contract kit | The standard library |

## Démarrer

```{raw} html
<div class="civiqhub-cards">
  <a class="civiqhub-card" href="verdicts/index.html">
    <div class="civiqhub-card-banner">
      <img class="only-light" src="_static/civiqhub-logo-light.svg" alt="" width="152" height="41">
      <img class="only-dark" src="_static/civiqhub-logo-dark.svg" alt="" width="152" height="41">
    </div>
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">Le triangle des verdicts</span>
      <p>Placez chaque proposition entre adopter, rejeter et débattre, avec la certitude de son verdict.</p>
    </div>
  </a>
  <a class="civiqhub-card" href="verdicts/dissensus.html">
    <div class="civiqhub-card-banner">
      <img class="only-light" src="_static/civiqhub-logo-light.svg" alt="" width="152" height="41">
      <img class="only-dark" src="_static/civiqhub-logo-dark.svg" alt="" width="152" height="41">
    </div>
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">Mesurer le dissensus</span>
      <p>Pourquoi la mesure de Leik, et ce que la variance ou le Gini auraient changé.</p>
    </div>
  </a>
  <a class="civiqhub-card" href="getting-started.html">
    <div class="civiqhub-card-banner">
      <img class="only-light" src="_static/civiqhub-logo-light.svg" alt="" width="152" height="41">
      <img class="only-dark" src="_static/civiqhub-logo-dark.svg" alt="" width="152" height="41">
    </div>
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">Premiers pas</span>
      <p>Installez la bibliothèque et lancez un premier calcul, sur des données synthétiques.</p>
    </div>
  </a>
  <a class="civiqhub-card" href="service.html">
    <div class="civiqhub-card-banner">
      <img class="only-light" src="_static/civiqhub-logo-light.svg" alt="" width="152" height="41">
      <img class="only-dark" src="_static/civiqhub-logo-dark.svg" alt="" width="152" height="41">
    </div>
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">Service de calcul</span>
      <p>Comment le service exécute le triangle et le co-clustering pour un backend.</p>
    </div>
  </a>
  <a class="civiqhub-card" href="model/index.html">
    <div class="civiqhub-card-banner">
      <img class="only-light" src="_static/civiqhub-logo-light.svg" alt="" width="152" height="41">
      <img class="only-dark" src="_static/civiqhub-logo-dark.svg" alt="" width="152" height="41">
    </div>
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">Co-clustering</span>
      <p>Les groupes de votants et les blocs de propositions qui votent de la même façon.</p>
    </div>
  </a>
  <a class="civiqhub-card" href="reference/index.html">
    <div class="civiqhub-card-banner">
      <img class="only-light" src="_static/civiqhub-logo-light.svg" alt="" width="152" height="41">
      <img class="only-dark" src="_static/civiqhub-logo-dark.svg" alt="" width="152" height="41">
    </div>
    <div class="civiqhub-card-body">
      <span class="civiqhub-card-title">Référence de l'API</span>
      <p>Chaque nom public, généré depuis les docstrings du code.</p>
    </div>
  </a>
</div>
```

```{toctree}
:hidden:
:caption: Décider ensemble

Accueil <self>
Premiers pas <getting-started>
Le triangle des verdicts <verdicts/index>
Service de calcul <service>
Serveur MCP <mcp>
```

```{toctree}
:hidden:
:caption: Comprendre les groupes

Co-clustering <model/index>
Exemples <examples>
```

```{toctree}
:hidden:
:caption: Référence

Référence de l'API <reference/index>
Plan de la bibliothèque <library-map>
Architecture <architecture>
Journal des versions <changelog>
```

```{toctree}
:hidden:
:caption: Projet

Code source <https://github.com/civiqhub/civiqhub-selene>
Contribuer <https://github.com/civiqhub/civiqhub-selene/blob/develop/CONTRIBUTING.md>
Licence <https://github.com/civiqhub/civiqhub-selene/blob/develop/LICENSE>
```
