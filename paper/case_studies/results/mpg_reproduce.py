"""Reproduces a driftcheck session. Generated 2026-11-27 10:57 UTC."""
import pandas as pd
from driftcheck import Settings, run_analysis

reference = pd.read_csv('mpg_reference.csv')
current = pd.read_csv('mpg_current.csv')
settings = Settings(seed=42, alpha=0.05, psi_bins=10, psi_threshold=0.2, mmd_permutations=200, mmd_max_rows=1000, classifier_folds=5, auc_threshold=0.6)
columns = ['cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'origin']

report = run_analysis(reference, current, settings, columns)
print(report.to_frame().to_string())
print(f"MMD p-value: {report.mmd_p_value:.4f}  drift={report.mmd_drift}")
print(f"Domain classifier AUC: {report.classifier_auc:.3f}  drift={report.classifier_drift}")
