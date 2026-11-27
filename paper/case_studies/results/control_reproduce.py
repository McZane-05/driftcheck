"""Reproduces a driftcheck session. Generated 2026-11-27 10:58 UTC."""
import pandas as pd
from driftcheck import Settings, run_analysis

reference = pd.read_csv('control_reference.csv')
current = pd.read_csv('control_current.csv')
settings = Settings(seed=42, alpha=0.05, psi_bins=10, psi_threshold=0.2, mmd_permutations=200, mmd_max_rows=1000, classifier_folds=5, auc_threshold=0.6)
columns = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']

report = run_analysis(reference, current, settings, columns)
print(report.to_frame().to_string())
print(f"MMD p-value: {report.mmd_p_value:.4f}  drift={report.mmd_drift}")
print(f"Domain classifier AUC: {report.classifier_auc:.3f}  drift={report.classifier_drift}")
