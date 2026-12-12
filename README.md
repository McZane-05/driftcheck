# Driftcheck

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24636432.svg)](https://doi.org/10.5281/zenodo.24636432) [![PyPI](https://img.shields.io/pypi/v/driftcheck-gui)](https://pypi.org/project/driftcheck-gui/)

Driftcheck tells you whether new data has drifted away from the data a model was trained on. Load two CSV files, press **Check for drift**, and it shows whether the data changed, which columns changed, which way and by how much. It runs offline, so sensitive data never leaves your computer.

![The Driftcheck window](docs/screenshot.png)

## What it runs

| Test | Level | What it answers |
|---|---|---|
| Kolmogorov–Smirnov | each number column | did the column's distribution change? |
| Chi-square | each text column, and number columns with 10 or fewer distinct values | did the share of each category change? |
| Population Stability Index | each column | how big is the change? (small below 0.1, moderate 0.1–0.2, large above 0.2), compared with the PSI that random re-splits of the same files reach ("by chance") |
| Domain classifier | whole rows | can a random forest tell old rows from new ones? (held-out AUC and p-value) |
| MMD permutation test | whole rows | did whole rows change, including how columns relate? |

All p-values (every column plus the two whole-row tests) go through one Holm correction, so on unchanged data the chance of a false "Drift detected" stays at about 5%. Benjamini-Hochberg or no correction can be chosen in Python. PSI describes the size of a change; it does not flag columns on its own.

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

table, summary = check_drift("reference.csv", "current.csv")              # Holm correction by default
print(table)            # one row per column: test, p-value, corrected p-value, PSI, size, averages, changed
print(summary["drift"], summary["classifier_auc"], summary["mmd_p_adjusted"])

table, summary = check_drift("reference.csv", "current.csv", correction="bh")   # or "none"
```

Example data: `python examples/make_example_data.py`, then `python examples/quickstart.py`.

## Validation

`paper/validation/run_validation.py` measures the false-alarm rate on 200 random splits of unchanged data and the detection rate for synthetic shifts of growing size; `paper/validation/check_mmd_frouros.py` checks the MMD against the Frouros implementation; `paper/case_studies/run_cases.py` reproduces the case studies in the paper. Results are saved next to the scripts.

## Reproducibility

Every random step uses the same seed (42), so the same two files always give the same results. **Save report (JSON)** saves every result together with the file names, the correction and the seed. **Save as Python script** writes a script that reruns the same analysis without the window.

## Running the tests

```
python -m coverage run --source=src/driftcheck -m pytest
python -m coverage report --omit="*/window.py,*__main__*"
```

## License

MIT. See `LICENSE`. To cite this software, use DOI [10.5281/zenodo.24636432](https://doi.org/10.5281/zenodo.24636432) or see `CITATION.cff`.
