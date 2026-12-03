# HCE and DREES opinion surveys

[HCE_DREES.ipynb](HCE_DREES.ipynb) is a worked example in French of ordinal co-clustering with SELENE. The saved tables and figures can be read directly on GitHub.

| Survey | Data used | Question |
| --- | --- | --- |
| DREES Opinion Barometer, 2025 | 4,002 respondents, nine items, five ordered levels | Does allowing the response rate to vary across co-clusters improve prediction? |
| HCE Sexism Barometer, 2026 report (2025 fieldwork) | 3,061 respondents, 22 Q10 items, six ordered levels | Does allowing a respondent’s role to vary between item blocks improve prediction? How do the learned blocks relate to the hostile and paternalistic item annotations? |

## Run the notebook

From the repository root, install the example dependencies in a Python 3.11+ environment and open the notebook.

```bash
python -m pip install -e ".[blocks]" "pandas>=2.2" matplotlib jupyterlab
python -m jupyter lab examples/hce_drees/HCE_DREES.ipynb
```

Set `PGM_DATA_DIR` before starting Jupyter, or edit `DATA` in the first code cell, to point to a local directory containing the survey extracts.

- **HCE** — Download the [HCE public CSV](https://www.data.gouv.fr/datasets/barometre-sexisme-2026-1) and name it `base-de-donnees-toluna-harris-barometre-sexisme-vague-5-2025-dgcs-hce-.csv`. The notebook also accepts the project’s prepared `q10_principal.csv`, `metadonnees_repondants.csv`, and `dictionnaire_items.csv` in the same directory. It estimates both models from these local data.
- **DREES** — The default reads the aggregate results saved by the authors of the DREES analysis. To re-estimate the models, place `barometre2025_diff.csv` from the [DREES Opinion Barometer](https://data.drees.solidarites-sante.gouv.fr/explore/assets/431_le-barometre-d-opinion/) in the data directory and set `RECALCULER_DREES = True`. The archived results cover the smaller search grid.

Read predictive scores within each survey. The HCE models use four respondent groups and two item blocks on the same held-out cells. The archived DREES comparison uses different dimensions for the two model families. The notebook records seeds, masking rules and SELENE versions. Respondent-level files stay in the local data directory.
