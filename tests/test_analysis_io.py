import json
import runpy

import pandas as pd
import pytest

from driftcheck import Settings, run_analysis
from driftcheck.core.analysis import align_columns
from driftcheck.io.files import environment, export_json, export_script, load_table


def test_run_analysis_finds_shifted_column(shifted):
    ref, cur = shifted
    calls = []
    report = run_analysis(ref, cur, Settings(mmd_permutations=50), progress=lambda f, m: calls.append(f))
    assert report.drifted_features == ["x"]
    assert report.classifier_drift and report.mmd_drift
    assert report.to_frame().iloc[0]["name"] == "x"
    assert calls[-1] == 1.0


def test_no_drift(same):
    ref, cur = same
    report = run_analysis(ref, cur, Settings(mmd_permutations=50))
    assert report.drifted_features == []
    assert not report.classifier_drift


def test_results_are_reproducible(shifted):
    ref, cur = shifted
    s = Settings(mmd_permutations=50, seed=11)
    a, b = run_analysis(ref, cur, s), run_analysis(ref, cur, s)
    assert a.to_frame().equals(b.to_frame()) and a.mmd_p_value == b.mmd_p_value


def test_align_columns():
    assert align_columns(pd.DataFrame(columns=["a", "b"]), pd.DataFrame(columns=["b", "c"])) == ["b"]
    with pytest.raises(ValueError):
        align_columns(pd.DataFrame(columns=["a"]), pd.DataFrame(columns=["z"]))


def test_settings_roundtrip(tmp_path):
    s = Settings(seed=7, alpha=0.01)
    s.save(tmp_path / "s.json")
    assert Settings.load(tmp_path / "s.json") == s


def test_load_table(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(p, index=False)
    assert len(load_table(p)) == 2
    with pytest.raises(ValueError):
        load_table(tmp_path / "d.txt")


def test_exports(tmp_path, shifted):
    ref, cur = shifted
    rp, cp = tmp_path / "ref.csv", tmp_path / "cur.csv"
    ref.to_csv(rp, index=False)
    cur.to_csv(cp, index=False)
    report = run_analysis(ref, cur, Settings(mmd_permutations=20))

    export_json(report, tmp_path / "r.json", str(rp), str(cp))
    data = json.loads((tmp_path / "r.json").read_text())
    assert data["settings"]["seed"] == 42 and len(data["features"]) == 3

    export_script(report, tmp_path / "s.py", str(rp), str(cp))
    runpy.run_path(str(tmp_path / "s.py"))  # the exported script must run

    assert "numpy" in environment()["packages"]
