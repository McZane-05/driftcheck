"""Use driftcheck from code, without the window.

Run make_example_data.py first.
"""
from pathlib import Path

from driftcheck import check_drift

here = Path(__file__).parent
table, summary = check_drift(here / "reference.csv", here / "current.csv")

print(table.round(4).to_string(index=False))
print(summary["columns_changed"], "of", summary["columns_total"], "columns changed")
print(f"Domain classifier AUC: {summary['classifier_auc']:.3f}")
print(f"MMD p-value: {summary['mmd_p']:.4f}")
