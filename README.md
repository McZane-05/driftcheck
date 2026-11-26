# driftcheck

driftcheck tells you whether new data has drifted away from the data a model was trained on. Load two CSV or Excel files, press Run, and it shows which columns changed and how much. It runs offline, so sensitive data never leaves your computer.

Tests it runs:

| Test | Level | What it measures |
|---|---|---|
| Kolmogorov–Smirnov | per numeric column | difference between the two distributions |
| Chi-square | per categorical column | difference in category frequencies |
| Population Stability Index | per column | size of the shift (above 0.2 counts as drift) |
| MMD permutation test | whole dataset | whether the joint distribution changed |
| Domain classifier | whole dataset | AUC of a model that tries to tell old rows from new (0.5 = no drift) |

Per-column p-values use a Bonferroni correction.

## Installation

Python 3.10 or later.

```
pip install driftcheck
```

From source:

```
git clone https://github.com/YOUR-USERNAME/driftcheck
cd driftcheck
pip install -e ".[dev]"
```

## Quick start

Open the app:

```
driftcheck
```

or `python -m driftcheck`. Then load the reference data, load the new data, and click **Run analysis**. Click a row in the table to see that column's distribution plot.

From Python:

```python
import pandas as pd
from driftcheck import Settings, run_analysis

report = run_analysis(pd.read_csv("reference.csv"), pd.read_csv("current.csv"), Settings(seed=42))
print(report.to_frame())
```

Example data: `python examples/make_example_data.py`, then `python examples/quickstart.py`.

## Screenshots

_Add screenshots of the main window to `docs/` and link them here._

## Reproducibility

Every random step uses one seed, set in the window or in `Settings(seed=...)`. Settings are saved to `~/.driftcheck_settings.json`. **Export JSON report** saves results, settings and package versions. **Export Python script** writes a script that reruns the same analysis without the GUI.

## Running the tests

```
python -m coverage run --source=src/driftcheck -m pytest
python -m coverage report --omit="*/gui/*,*__main__*"
```

## License

MIT. See `LICENSE`. To cite this software, see `CITATION.cff`.
