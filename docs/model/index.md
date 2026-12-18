# Block models

Co-clustering finds groups of voters and blocks of items that vote alike: who agrees with whom, and on what. Where the [Agora](../agora/index.md) reads each item on its own, co-clustering reads the whole matrix of votes. This section writes down its mathematics as the code computes it: the data a block model reads, the models of co-clustering, how they are estimated and started, how a shape is compared to another, and what a result says. It is written for whoever wants to check a result, review a method or extend one: each formula comes with the name the code gives each symbol, and with the file that computes it.

The guides say how to use the library; the reference says what each name does. This section says why the numbers are what they are.

## From the stochastic block model to the models of SELENE

The two models of the engine close a line of models in which each step changes one thing in the step before it.

| Model | Reads | Membership | Estimated by | Shape compared by |
| --- | --- | --- | --- | --- |
| Stochastic block model (Daudin, Picard and Robin 2008) | A graph: a binary relation between the nodes of one set | One class | Variational expectation-maximisation | The integrated classification likelihood |
| Latent block model (Govaert and Nadif 2003) | A matrix whose rows and columns are two different sets | One group of rows; each column to one block | Classification expectation-maximisation | — |
| Ordinal latent block model (Corneli, Bouveyron and Latouche 2020) | Ordinal answers: a hidden normal opinion cut by thresholds, with answers missing not at random | One group; each item to one block | Classification expectation-maximisation | The integrated completed likelihood |
| {py:class}`~civiqhub_selene.blocks.LatentBlockModel` | Votes on scales of two levels or more, with three states per cell | One group; each item to one block | Classification expectation-maximisation | The integrated completed likelihood, or votes held out |
| {py:class}`~civiqhub_selene.blocks.MixedMembershipBlockModel` | The same votes | One group on each block of items | Exact expectation-maximisation over every choice of a group per block | Votes held out |

Two choices of the engine differ from the stochastic block model as it is usually taught:

- **No variational approximation.** The single-membership model maximises the classified likelihood, as Govaert and Nadif do, and the mixed-membership model computes its expectation step exactly, over the $Q^L$ profiles of a voter. [The latent block model](latent-block-model.md#beside-the-classified-likelihood) says what the variational route would add.
- **Abstention is modelled, exposure is not.** Each co-cluster has its own rate of votes among the cells shown, so an abstention is a state the models read. The cells that were not shown are left out of the likelihood, as missing at random ([The data](data.md#the-cells-that-are-not-shown)): the engine does not model which items a voter was shown.

[Notation](notation.md#the-same-objects-in-the-literature) maps the letters of these pages to those of Daudin, Picard and Robin (2008) and of the course poster that uses the engine.

## The code is the authority

Each page of the section states the commit of the code against which its formulas were checked, and cites the file and the lines that compute each of them. Where a page and the code disagree, the code says what the library does: the page is wrong, and the difference is reported as an issue of the repository.

Every symbol is defined once, on the page [Notation](notation.md), and keeps that meaning on every page.

## What the engine does not do

A result describes a group of voters; it decides nothing. It carries its value, or an absence that says why there is none, and the provenance that lets anyone compute it again.

The section describes what the code holds, and nothing else. As of the commit each page states:

- the co-clustering models are estimated by classification expectation-maximisation (one group per voter) and by exact expectation-maximisation (mixed memberships); no variational method is part of the engine;
- no function chooses the numbers of groups and of blocks: a shape is compared to another by the quantities each result reports;
- a co-clustering result carries no uncertainty: no standard error, no interval;
- the ordinal family reads the counts of the votes of one item: its dissensus is Leik's, and the [Agora](../agora/index.md) places it between reject, debate and adopt; no other measure of dissensus (variance, Gini) is implemented.

## Reading order

The pages build on one another, in this order. Those that are not written yet are listed without a link.

1. [Notation](notation.md): the letters of the section, the names of the code they stand for, and the conventions.
2. [The data](data.md): the matrix of votes, its three states per cell, the scale, and the counts the models read.
3. [The response models](response-models.md): what a co-cluster says about the cells it holds.
4. [The latent block model](latent-block-model.md): one group per voter, one block per item.
5. [The mixed-membership model](mixed-membership.md): a voter follows different groups on different blocks.
6. [The estimation](estimation.md): the loop every block model shares, its convergence, its starts and its determinism.
7. [The starts](initialization.md): random, spectral and fixed.
8. [Choosing the shape](choosing-the-shape.md): the integrated completed likelihood and the likelihood of held-out votes.
9. [Reading the results](reading-results.md): memberships, roles, agreement between two results, what is identifiable.
10. [Cost and numerical safeguards](complexity.md).
11. [From the API to the formulas](api-to-formulas.md): each public name and the formulas it holds or computes.
12. [Glossary](glossary.md) and [References](references.md): the words of the section, and the works the code and the pages cite.
13. [The ordinal family](ordinal.md): the counts of the votes of an item or of a co-cluster, their shares, and the formulas of the Agora. It is read with the [Agora](../agora/index.md).

```{toctree}
:hidden:

The data <data>
The response models <response-models>
The latent block model <latent-block-model>
The mixed-membership model <mixed-membership>
The estimation <estimation>
The starts <initialization>
Choosing the shape <choosing-the-shape>
Reading the results <reading-results>
Cost and numerical safeguards <complexity>
From the API to the formulas <api-to-formulas>
```
