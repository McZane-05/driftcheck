"""Drift tests: KS, chi-square, PSI, MMD and a domain classifier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


@dataclass
class TestResult:
    """Outcome of a two-sample test on one feature or on the whole dataset."""

    statistic: float
    p_value: float | None
    drift: bool


def is_numeric(series: pd.Series) -> bool:
    """True if the column should be treated as numeric."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def ks_test(ref: pd.Series, cur: pd.Series, alpha: float = 0.05) -> TestResult:
    """Two-sample Kolmogorov-Smirnov test for a numeric feature."""
    a, b = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    if len(a) == 0 or len(b) == 0:
        raise ValueError("KS test needs at least one non-missing value in each sample")
    stat, p = stats.ks_2samp(a, b)
    return TestResult(float(stat), float(p), bool(p < alpha))


def chi2_test(ref: pd.Series, cur: pd.Series, alpha: float = 0.05) -> TestResult:
    """Chi-square test of homogeneity for a categorical feature."""
    a, b = ref.dropna().astype(str), cur.dropna().astype(str)
    cats = sorted(set(a) | set(b))
    table = np.array([[(a == c).sum() for c in cats], [(b == c).sum() for c in cats]])
    if len(cats) < 2:
        return TestResult(0.0, 1.0, False)
    stat, p, _, _ = stats.chi2_contingency(table)
    return TestResult(float(stat), float(p), bool(p < alpha))


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10, threshold: float = 0.2) -> TestResult:
    """Population Stability Index. Numeric features use quantile bins of the reference."""
    eps = 1e-6
    a, b = ref.dropna(), cur.dropna()
    if is_numeric(a):
        edges = np.unique(np.quantile(a.to_numpy(float), np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            edges = np.array([a.min(), a.max()])
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(a, edges)[0] / len(a)
        q = np.histogram(b, edges)[0] / len(b)
    else:
        cats = sorted(set(a.astype(str)) | set(b.astype(str)))
        p = np.array([(a.astype(str) == c).mean() for c in cats])
        q = np.array([(b.astype(str) == c).mean() for c in cats])
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    value = float(np.sum((q - p) * np.log(q / p)))
    return TestResult(value, None, bool(value > threshold))


def _rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    d = np.sum(x**2, 1)[:, None] + np.sum(y**2, 1)[None, :] - 2 * x @ y.T
    return np.exp(-gamma * np.maximum(d, 0))


def _mmd2(k: np.ndarray, n: int) -> float:
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    return float(kxx.mean() + kyy.mean() - 2 * kxy.mean())


def mmd_test(
    ref: np.ndarray,
    cur: np.ndarray,
    permutations: int = 200,
    max_rows: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> TestResult:
    """Multivariate MMD permutation test with an RBF kernel (median heuristic)."""
    rng = np.random.default_rng(seed)
    if len(ref) > max_rows:
        ref = ref[rng.choice(len(ref), max_rows, replace=False)]
    if len(cur) > max_rows:
        cur = cur[rng.choice(len(cur), max_rows, replace=False)]
    z = np.vstack([ref, cur])
    n = len(ref)
    norms = np.sum(z**2, 1)
    sq = np.maximum(norms[:, None] + norms[None, :] - 2 * z @ z.T, 0)
    median = np.median(sq[sq > 0]) if np.any(sq > 0) else 1.0
    k = _rbf_kernel(z, z, 1.0 / median)
    observed = _mmd2(k, n)
    count = 0
    for _ in range(permutations):
        idx = rng.permutation(len(z))
        if _mmd2(k[np.ix_(idx, idx)], n) >= observed:
            count += 1
    p = (count + 1) / (permutations + 1)
    return TestResult(observed, float(p), bool(p < alpha))


def domain_classifier_test(
    ref: np.ndarray,
    cur: np.ndarray,
    folds: int = 5,
    auc_threshold: float = 0.6,
    seed: int = 42,
) -> tuple[TestResult, np.ndarray]:
    """Train a classifier to tell reference rows from new rows.

    Returns the cross-validated ROC AUC (0.5 means no drift) and the
    feature importances of a model fitted on all rows.
    """
    x = np.vstack([ref, cur])
    y = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
    model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    proba = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, proba))
    model.fit(x, y)
    return TestResult(auc, None, bool(auc > auc_threshold)), model.feature_importances_
