# Load votes

A co-clustering reads a {py:class}`~civiqhub_selene.blocks.VoteMatrix`: one row per voter, one column per item, and in each cell one of three states. This page builds a matrix from records, from a table of survey answers and from a CSV file. It needs the `blocks` extra. The tests of the repository run every Python block of this page and compare what it prints with the output shown.

## Three states per cell

A cell of the matrix is

- **voted**: the item was shown to the voter, who gave a score;
- **shown without a vote**: the item was shown and the voter abstained;
- **not shown**: the item never reached the voter.

An empty cell is never a zero nor a neutral answer. An abstention is a state the models read, with its own rate in each co-cluster; a cell that is not shown enters no computation ([The data](../model/data.md#three-states-per-cell)).

## From records

{py:meth}`~civiqhub_selene.blocks.VoteMatrix.from_records` takes `(voter, item, score)` triples. Without `shown`, every cell counts as shown, so that an empty cell is an abstention; with `shown`, the cells it lists and the voted cells are shown, and the others are not.

```python
from civiqhub_selene.blocks import VoteMatrix

votes = VoteMatrix.from_records(
    [("ana", "bike lanes", 2), ("ana", "parking fee", -1), ("ben", "bike lanes", 1)],
    shown=[("ben", "parking fee"), ("cleo", "bike lanes")],
    voters=["ana", "ben", "cleo"],
)
print(votes)
print(votes.shown.astype(int))
```

```text
VoteMatrix(3 voters x 2 items, 3 votes, 5 levels)
83.3% of the 6 cells shown, 60.0% of the shown cells voted
[[1 1]
 [1 1]
 [1 0]]
```

Ben saw the parking fee and abstained; Cleo saw the bike lanes and abstained, and never saw the parking fee. The other constructors, `from_table`, `from_arrays` and `from_responses`, are documented on {py:class}`~civiqhub_selene.blocks.data.VoteMatrix`.

## From survey answers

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
[Items on several scales](../scales.md) and [The response models: items on several
scales](../model/response-models.md#items-on-several-scales), equations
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

## Synthetic votes

{py:func}`~civiqhub_selene.blocks.synthetic.make_votes` draws a matrix from a truth that it plants: groups of voters, blocks of items, and the votes of each group on each block. Use it to check that a model finds what was planted before running it on real votes ([The data](../model/data.md#a-generative-process-make_votes)).

## Items on several scales

A survey rarely asks every question on one scale. [Items on several scales](../scales.md) declares the scale of each item, runs a model and reads a result whose items do not share a scale.

```{toctree}
:hidden:

Items on several scales <../scales>
```
