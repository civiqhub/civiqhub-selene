# Contributing to civiqhub-selene

`civiqhub-selene` is in early development. This guide explains how to contribute. Decisions, reviews and releases are described in [`GOVERNANCE.md`](GOVERNANCE.md).

## Developer Certificate of Origin

Every commit carries a sign-off certifying that you have the right to submit it under the project's license, as defined by the [Developer Certificate of Origin 1.1](https://developercertificate.org).

Sign off with:

```bash
git commit -s -m "Fix typo in README"
```

This appends a line with your real name and email:

```
Signed-off-by: Jane Doe <jane.doe@example.org>
```

The sign-off email must match the commit author email. To sign off commits you already made on a branch: `git rebase --signoff develop`. The `dco` job of the CI runs on every pull request and lists any commit without a matching sign-off.

The DCO certifies that you may contribute; it does not transfer your copyright to CiviqHub SAS. If you contribute on behalf of an employer or a client, make sure they allow it before signing off.

## License of contributions

Contributions are accepted under the [Apache License 2.0](LICENSE), the project's license (inbound equals outbound). Start each new source file with:

```python
# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0
```

You may add your own copyright line above the SPDX identifier for a substantial new file. Do not copy code from another project, including the MPL-2.0 `civiqhub` SDK, without checking that its license allows it and recording its attribution in [`NOTICE`](NOTICE).

## Dependency policy

- **Core:** the engine relies on the standard library (dataclasses, enums, protocols). NumPy and SciPy are added when a method actually needs them, not in advance. Co-clustering needs NumPy: it lives in `civiqhub_selene.blocks`, behind the `blocks` extra, and the package root and `ordinal` never import it.
- **Optional:** heavy dependencies (embedding models, graph libraries, data adapters) live in the extras declared in `pyproject.toml` and are never imported by the core. The figures of `civiqhub_selene.viz` need NetworkX and Matplotlib, behind the `viz` extra; no other part of the engine imports `viz`.
- **Boundaries:** the engine depends on neither the `civiqhub` SDK, nor the CiviqHub backend, nor any network service. The service wrapper under `services/api` keeps its own dependencies; they never enter the scientific package.
- **Licenses:** every dependency, optional ones included, uses a permissive license compatible with Apache-2.0 (BSD, MIT, Apache-2.0, PSF). GPL and AGPL dependencies are excluded by project policy. Model weights and datasets keep their own licenses and are checked separately. Discuss any new dependency in an issue before adding it.
- **Development tools:** linters, type checkers, test libraries and documentation tools live in the dependency groups of `pyproject.toml`, never in the dependencies or the extras: they are not installed with the package and are not redistributed. They may use another OSI-approved license when no permissive equivalent exists; Hypothesis (MPL-2.0), used for property-based tests, is the one such tool. GPL and AGPL tools stay excluded.

## Scientific contributions

Each method ships with:

1. its mathematical definition in the docstring, with the reference it comes from;
2. its uncertainty (variance, interval or posterior) whenever one can be computed;
3. explicit, typed and versioned parameters with documented defaults, so that a published result can be reproduced with the same settings; an example value is not a validated calibration;
4. unit tests on known cases: empty input, unanimity, extreme splits, small samples and exact threshold values;
5. property-based tests for its invariants, and reference vectors under `tests/vectors` with their numerical tolerance.

Methods are deterministic: any randomness takes an explicit seed, and any model is selected explicitly by the caller and recorded in the result. Results describe a group and decide nothing.

Changing the output of an existing method, its defaults or a reference vector is a scientific change: say so in the pull request, justify it, and list it in [`CHANGELOG.md`](CHANGELOG.md).

## Documentation

The documentation site is built from the Markdown pages under [`docs/`](docs) and from the docstrings. [`docs/README.md`](docs/README.md) says how to build it, how to write a page and how the site is published. Three rules are checked by the CI:

- a public module declares its `__all__` and has a page in the reference;
- every Python block of `README.md` and of the pages runs, and prints the output the page shows;
- the site builds without a warning.
- the page [`docs/mcp.md`](docs/mcp.md) documents every tool, resource, prompt, setting and `SELENE_MCP_*` variable of the MCP server.

## Data

Tests, vectors, examples and documentation use synthetic data only. The notebooks of `examples/` read files drawn by `examples/data/make_data.py`; [`examples/README.md`](examples/README.md) says how to run and save them. Never commit data from real participants, even anonymised, and never include such data in an issue or a pull request. The one exception is the case study [`examples/hce_drees/`](examples/hce_drees/README.md), which applies the models to public open data (the HCE Sexism Barometer, published on data.gouv.fr, and in its deprecated version the DREES Opinion Barometer): whoever runs it downloads the files, the repository never holds them, and the notebooks are saved with aggregate results only. The rule stands for everything else.

## Service contributions

The service under `services/api` adapts HTTP requests to the engine; it does not compute anything itself. A change to its schemas updates [`services/api/openapi.yaml`](services/api/openapi.yaml), the fixtures (`python services/api/contract/make_fixtures.py`) and the contract tests in the same pull request, and follows the compatibility policy of [`services/api/README.md`](services/api/README.md): `/v1` only grows.

The MCP server under `services/mcp` exposes the engine to agents. Its documentation, [`docs/mcp.md`](docs/mcp.md), is versioned with it: a change to a tool, a setting, a variable, a default, a limit or the way to run or expose it updates that page, [`services/mcp/README.md`](services/mcp/README.md) and the changelog in the same pull request.

## Development workflow

```bash
git clone https://github.com/civiqhub/civiqhub-selene
cd civiqhub-selene
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[viz]" --group dev
ruff check && ruff format --check
mypy
pytest
```

To build the documentation site, with Python 3.13 or later:

```bash
pip install -e ".[viz]" --group docs
python -m sphinx -W -b html docs docs/_build/html
```

1. Open an issue describing the change, unless it is a small fix.
2. Branch from `develop`, with signed-off commits.
3. Open a pull request to `develop` linked to the issue; all CI checks must pass.
4. A maintainer reviews and merges; scientific changes also get a scientific review.

`develop` is the integration branch. Releases go through a `release/X.Y.Z` branch merged into `main`, tagged `vX.Y.Z`, then merged back into `develop`. Urgent fixes branch from `main`.

## Citation

If your contribution implements a published method, add its reference to the docstring. If you publish research using `civiqhub-selene`, cite it with [`CITATION.cff`](CITATION.cff).
