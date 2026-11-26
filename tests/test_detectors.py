import numpy as np
import pandas as pd
import pytest

from driftcheck.core import detectors


def test_ks_detects_shift(shifted):
    ref, cur = shifted
    assert detectors.ks_test(ref["x"], cur["x"]).drift
    assert not detectors.ks_test(ref["y"], cur["y"], alpha=0.01).drift


def test_ks_empty_raises():
    with pytest.raises(ValueError):
        detectors.ks_test(pd.Series([np.nan]), pd.Series([1.0]))


def test_chi2_categorical():
    a = pd.Series(["a"] * 200 + ["b"] * 200)
    b = pd.Series(["a"] * 350 + ["b"] * 50)
    assert detectors.chi2_test(a, b).drift
    assert not detectors.chi2_test(a, a).drift


def test_chi2_single_category():
    s = pd.Series(["a"] * 10)
    assert detectors.chi2_test(s, s).p_value == 1.0


def test_psi_zero_for_identical(same):
    ref, _ = same
    assert detectors.psi(ref["x"], ref["x"]).statistic == pytest.approx(0, abs=1e-6)


def test_psi_flags_shift(shifted):
    ref, cur = shifted
    assert detectors.psi(ref["x"], cur["x"]).drift
    assert not detectors.psi(ref["y"], cur["y"]).drift


def test_psi_categorical_and_constant():
    assert detectors.psi(pd.Series(list("aab")), pd.Series(list("bbb"))).statistic > 0
    const = pd.Series([1.0] * 20)
    assert detectors.psi(const, const).statistic == pytest.approx(0, abs=1e-6)


def test_mmd(shifted, same):
    r, c = shifted
    assert detectors.mmd_test(r[["x", "y"]].to_numpy(), c[["x", "y"]].to_numpy(), 100).drift
    r, c = same
    res = detectors.mmd_test(r[["x", "y"]].to_numpy(), c[["x", "y"]].to_numpy(), 100)
    assert res.p_value > 0.01


def test_mmd_subsamples_and_is_seeded():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(300, 2)), rng.normal(size=(300, 2))
    r1 = detectors.mmd_test(a, b, 50, max_rows=100, seed=7)
    r2 = detectors.mmd_test(a, b, 50, max_rows=100, seed=7)
    assert r1 == r2


def test_domain_classifier(shifted, same):
    r, c = shifted
    res, imp = detectors.domain_classifier_test(r[["x", "y"]].to_numpy(), c[["x", "y"]].to_numpy())
    assert res.drift and imp[0] > imp[1]
    r, c = same
    res, _ = detectors.domain_classifier_test(r[["x", "y"]].to_numpy(), c[["x", "y"]].to_numpy())
    assert not res.drift
