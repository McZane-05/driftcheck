"""Use driftcheck from code, without the GUI.

Run make_example_data.py first.
"""
from pathlib import Path

import pandas as pd

from driftcheck import Settings, run_analysis

here = Path(__file__).parent
reference = pd.read_csv(here / "reference.csv")
current = pd.read_csv(here / "current.csv")

report = run_analysis(reference, current, Settings(seed=42))
print(report.to_frame().to_string())
print("Drifted features:", report.drifted_features)
print(f"Domain classifier AUC: {report.classifier_auc:.3f}")
