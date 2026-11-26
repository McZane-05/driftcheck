"""Load datasets and export reports, reproducible scripts and environment info."""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

from driftcheck.core.analysis import DriftReport

PACKAGES = ["driftcheck-gui", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]


def load_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Excel file into a DataFrame."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def environment() -> dict:
    """Python, OS and package versions, for reproducibility."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions}


def export_json(report: DriftReport, path: str | Path, ref_path: str = "", cur_path: str = "") -> None:
    """Write the full report, settings and environment to JSON."""
    data = {
        "created": datetime.now(timezone.utc).isoformat(),
        "reference_file": str(ref_path),
        "current_file": str(cur_path),
        "settings": asdict(report.settings),
        "environment": environment(),
        "n_reference": report.n_reference,
        "n_current": report.n_current,
        "mmd": {"statistic": report.mmd_statistic, "p_value": report.mmd_p_value, "drift": report.mmd_drift},
        "domain_classifier": {"auc": report.classifier_auc, "drift": report.classifier_drift},
        "features": [asdict(f) for f in report.features],
    }
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def export_script(report: DriftReport, path: str | Path, ref_path: str, cur_path: str) -> None:
    """Write a Python script that reproduces this analysis without the GUI."""
    s = asdict(report.settings)
    args = ", ".join(f"{k}={v!r}" for k, v in s.items())
    cols = [f.name for f in report.features]
    script = f'''"""Reproduces a driftcheck session. Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC."""
import pandas as pd
from driftcheck import Settings, run_analysis

reference = pd.read_csv({str(ref_path)!r})
current = pd.read_csv({str(cur_path)!r})
settings = Settings({args})
columns = {cols!r}

report = run_analysis(reference, current, settings, columns)
print(report.to_frame().to_string())
print(f"MMD p-value: {{report.mmd_p_value:.4f}}  drift={{report.mmd_drift}}")
print(f"Domain classifier AUC: {{report.classifier_auc:.3f}}  drift={{report.classifier_drift}}")
'''
    Path(path).write_text(script, encoding="utf-8")
