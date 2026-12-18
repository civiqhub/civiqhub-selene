# HCE Sexism Barometer: ordinal co-clustering case study

[HCE.ipynb](HCE.ipynb) is the notebook of the course project of Probabilistic Graphical
Models (MVA, 2026), in French. The saved tables and figures can be read directly on
GitHub.

| Part | What it computes | Data |
| --- | --- | --- |
| 1 · The foundation | The stochastic block model of Daudin, Picard and Robin (2008), recoded in NumPy: variational EM and ICL | simulated graphs |
| 2 · Ordinal bipartite graphs | OLBM (one group per respondent) against MM-OLBM (one role per block of items), on held-out cells | planted matrix |
| 3 · HCE | Do hostile and paternalistic items form two blocks? Does a respondent keep the same role on both? | 3,061 respondents, 22 Q10 items, six ordered levels |

[HCE_DREES_deprecated.ipynb](HCE_DREES_deprecated.ipynb) is the earlier version, which
also covered the DREES Opinion Barometer (2025 wave). It is kept for reference and no
longer maintained.

## Run the notebook

From the repository root, install the example dependencies in a Python 3.11+ environment
and open the notebook.

```bash
python -m pip install -e ".[blocks]" "pandas>=2.2" matplotlib jupyterlab
python -m jupyter lab examples/hce_drees/HCE.ipynb
```

Parts 1 and 2 use simulated data only. For part 3, download the
[HCE public CSV](https://www.data.gouv.fr/datasets/barometre-sexisme-2026-1) and name it
`base-de-donnees-toluna-harris-barometre-sexisme-vague-5-2025-dgcs-hce-.csv`. Put it next
to the notebook or in `data/`, or set `PGM_DATA_DIR` to its folder before starting
Jupyter. The notebook also accepts the project's prepared `q10_principal.csv`,
`metadonnees_repondants.csv` and `dictionnaire_items.csv` in the same directory.

Read predictive scores within the survey: both models use four respondent groups and two
item blocks on the same held-out cells. The notebook records seeds, masking rules and
SELENE versions. Respondent-level files stay in the local data directory.
