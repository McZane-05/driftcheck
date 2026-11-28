# driftcheck

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24585169.svg)](https://doi.org/10.5281/zenodo.24585169) [![PyPI](https://img.shields.io/pypi/v/driftcheck-gui)](https://pypi.org/project/driftcheck-gui/)

driftcheck tells you whether new data has drifted away from the data a model was trained on. Load two CSV files, press Check for drift, and it shows which columns changed and how much. It runs offline, so sensitive data never leaves your computer.

Tests it runs:

| Test | Level | What it measures |
|---|---|---|
| Kolmogorov–Smirnov | per numeric column | difference between the two distributions |
| Chi-square | per categorical column | difference in category frequencies |
| Population Stability Index | per column | size of the shift (above 0.2 counts as drift) |
| MMD permutation test | whole dataset | whether the joint distribution changed |
| Domain classifier | whole dataset | AUC of a model that tries to tell old rows from new (0.5 = no drift) |

A column counts as drifted if its p-value is below 0.05 or its PSI is above 0.2.

## Installation

Python 3.10 or later.

```
pip install driftcheck-gui
```

From source:

```
git clone https://github.com/McZane-05/driftcheck
cd driftcheck
pip install -e ".[dev]"
```

## Quick start

Open the app:

```
driftcheck
```

or `python -m driftcheck`. Choose the old data, choose the new data, and click **Check for drift**. Click a row in the table to compare that column's old and new values in a chart.

From Python:

```python
from driftcheck import check_drift

table, summary = check_drift("reference.csv", "current.csv")
print(table)                       # one row per column: test, p-value, PSI, changed
print(summary["classifier_auc"], summary["mmd_p"])
```

Example data: `python examples/make_example_data.py`, then `python examples/quickstart.py`.

## Screenshots

_Add screenshots of the main window to `docs/` and link them here._

## Reproducibility

Every random step uses the same seed (42), so the same two files always give the same results. **Save report (JSON)** saves every result together with the file names and the seed. **Save as Python script** writes a script that reruns the same analysis without the window.

## Running the tests

```
python -m coverage run --source=src/driftcheck -m pytest
python -m coverage report --omit="*/window.py,*__main__*"
```

## License

MIT. See `LICENSE`. To cite this software, use DOI [10.5281/zenodo.24585169](https://doi.org/10.5281/zenodo.24585169) or see `CITATION.cff`.
