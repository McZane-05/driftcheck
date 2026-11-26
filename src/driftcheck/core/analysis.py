"""Run every drift test on two datasets and collect the results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from driftcheck.core import detectors
from driftcheck.core.settings import Settings


@dataclass
class FeatureResult:
    """Per-feature drift results."""

    name: str
    kind: str  # "numeric" or "categorical"
    test_name: str  # "KS" or "Chi2"
    statistic: float
    p_value: float
    psi: float
    importance: float
    drift: bool


@dataclass
class DriftReport:
    """Everything one analysis produced."""

    settings: Settings
    n_reference: int
    n_current: int
    features: list[FeatureResult] = field(default_factory=list)
    mmd_statistic: float = 0.0
    mmd_p_value: float = 1.0
    mmd_drift: bool = False
    classifier_auc: float = 0.5
    classifier_drift: bool = False

    @property
    def drifted_features(self) -> list[str]:
        """Names of features flagged by the per-feature test or by PSI."""
        return [f.name for f in self.features if f.drift]

    def to_frame(self) -> pd.DataFrame:
        """Per-feature results as a table, most drifted first."""
        df = pd.DataFrame([f.__dict__ for f in self.features])
        return df.sort_values("psi", ascending=False).reset_index(drop=True)


def align_columns(ref: pd.DataFrame, cur: pd.DataFrame) -> list[str]:
    """Columns present in both datasets, in reference order."""
    common = [c for c in ref.columns if c in cur.columns]
    if not common:
        raise ValueError("The two datasets have no columns in common")
    return common


def _encode(ref: pd.DataFrame, cur: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Numeric matrix for the multivariate tests: one-hot categoricals, median-fill, standardise."""
    both = pd.concat([ref, cur], keys=["r", "c"])
    both = pd.get_dummies(both, dummy_na=False).astype(float)
    both = both.fillna(both.median())
    std = both.std().replace(0, 1)
    both = (both - both.mean()) / std
    return both.loc["r"].to_numpy(), both.loc["c"].to_numpy()


def run_analysis(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    settings: Settings | None = None,
    columns: list[str] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> DriftReport:
    """Compare two datasets and return a DriftReport.

    progress, if given, is called with (fraction_done, message).
    """
    s = settings or Settings()
    np.random.seed(s.seed)
    cols = columns or align_columns(reference, current)
    ref, cur = reference[cols], current[cols]
    say = progress or (lambda frac, msg: None)

    # Bonferroni correction across per-feature tests
    alpha_feature = s.alpha / len(cols)

    say(0.1, "Encoding data")
    xr, xc = _encode(ref, cur)

    say(0.2, "Training domain classifier")
    clf, importances = detectors.domain_classifier_test(
        xr, xc, s.classifier_folds, s.auc_threshold, s.seed
    )
    encoded_names = pd.get_dummies(pd.concat([ref, cur]), dummy_na=False).columns
    imp_by_col = {c: 0.0 for c in cols}
    for name, value in zip(encoded_names, importances):
        base = next((c for c in cols if name == c or name.startswith(f"{c}_")), None)
        if base is not None:
            imp_by_col[base] += float(value)

    say(0.5, "Running MMD test")
    mmd = detectors.mmd_test(xr, xc, s.mmd_permutations, s.mmd_max_rows, s.alpha, s.seed)

    report = DriftReport(
        settings=s,
        n_reference=len(ref),
        n_current=len(cur),
        mmd_statistic=mmd.statistic,
        mmd_p_value=float(mmd.p_value),
        mmd_drift=mmd.drift,
        classifier_auc=clf.statistic,
        classifier_drift=clf.drift,
    )

    for i, c in enumerate(cols):
        say(0.8 + 0.2 * i / len(cols), f"Testing {c}")
        numeric = detectors.is_numeric(ref[c])
        test = (detectors.ks_test if numeric else detectors.chi2_test)(ref[c], cur[c], alpha_feature)
        p = detectors.psi(ref[c], cur[c], s.psi_bins, s.psi_threshold)
        report.features.append(
            FeatureResult(
                name=c,
                kind="numeric" if numeric else "categorical",
                test_name="KS" if numeric else "Chi2",
                statistic=test.statistic,
                p_value=float(test.p_value),
                psi=p.statistic,
                importance=imp_by_col[c],
                drift=test.drift or p.drift,
            )
        )
    say(1.0, "Done")
    return report
