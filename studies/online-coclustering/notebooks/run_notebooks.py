# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Run the notebooks of the study from the top and save them with their outputs.

Needs the ``notebooks`` dependency group of the study::

    python -m pip install -e ".[viz]" -e studies/online-coclustering \
        --group studies/online-coclustering/pyproject.toml:notebooks
    python studies/online-coclustering/notebooks/run_notebooks.py
    python studies/online-coclustering/notebooks/run_notebooks.py live.ipynb

Each notebook runs in a fresh kernel, from this folder. The outputs of the cells tagged
``no-save`` (an animation embedded in the page: megabytes) are not saved, nor are the
timestamps that Jupyter can record in the cells, so that a diff only shows what changed.
"""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent


def run(path: Path) -> None:
    notebook = nbformat.read(path, as_version=4)  # type: ignore[no-untyped-call]
    NotebookClient(
        notebook,
        timeout=1200,
        kernel_name="python3",
        record_timing=False,
        resources={"metadata": {"path": str(HERE)}},
    ).execute()
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)
        if "no-save" in cell.metadata.get("tags", []):
            cell.outputs = []
            cell.execution_count = None
    nbformat.write(notebook, path)  # type: ignore[no-untyped-call]
    print(f"ran {path.name}")


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(path.name for path in HERE.glob("*.ipynb"))
    for name in names:
        run(HERE / name)
