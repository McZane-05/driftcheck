"""Validation experiments for the Driftcheck paper (v0.3.0).

1. Null splits: random halves of the white wine data, where nothing changed.
   How often does each test, and the overall verdict, raise a false alarm?
   Run at three sample sizes, for v0.3.0 and for the old v0.2.0 rules.
2. Synthetic shifts of growing size added to one half (mean, spread,
   correlation, category mix). How often is each shift caught?
3. A gradual, real shift: UCI Bike Sharing, 2011 vs 2012.

Run:  python run_validation.py   (about 1 hour on 2 cores)
Results go to results/ as CSV files and charts.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from driftcheck.engine import check_drift

HERE = Path(__file__).parent
DATA = HERE.parent / "case_studies" / "data"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))
import engine_v020  # the published v0.2.0 engine, kept unchanged for comparison

WINE = pd.read_csv(DATA / "winequality-white.csv", sep=";").drop(columns="quality")
REPS_NULL = 200
REPS_POWER = 100
SIZES = [100, 300, 1000]
JOBS = 2


def halves(seed, n):  # two disjoint random samples of n rows from white wine
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(WINE))
    return WINE.iloc[idx[:n]].reset_index(drop=True), WINE.iloc[idx[n:2 * n]].reset_index(drop=True)


def v020_rules(old, new):  # the old verdict: any p < 0.05 or PSI > 0.2, CV AUC > 0.6, MMD p < 0.05
    t = engine_v020.column_tests(old, new)
    both = engine_v020.to_numbers(old, new)
    auc, _ = engine_v020.classifier_test(both, len(old))
    _, mmd_p = engine_v020.mmd_test(both, len(old))
    return {
        "col_p": bool((t["p_value"] < 0.05).any()),
        "col_psi": bool((t["psi"] > 0.2).any()),
        "columns": bool(t["changed"].any()),
        "classifier": bool(auc > 0.6),
        "mmd": bool(mmd_p < 0.05),
        "verdict": bool(t["changed"].any() or auc > 0.6 or mmd_p < 0.05),
        "auc": auc,
    }


def null_run(seed, n):
    old, new = halves(seed, n)
    row = {"seed": seed, "n": n}
    for corr in ("none", "holm", "bh"):
        t, s = check_drift(old, new, correction=corr)
        row[f"{corr}_columns"] = bool(t["changed"].any())
        row[f"{corr}_classifier"] = bool(s["classifier_changed"])
        row[f"{corr}_mmd"] = bool(s["mmd_changed"])
        row[f"{corr}_verdict"] = s["drift"]
    row["auc_v030"] = s["classifier_auc"]
    for k, v in v020_rules(old, new).items():
        row[f"v020_{k}"] = v
    return row


# ---------- synthetic shifts, applied to the "new" half ----------
def add_batch(df, rng, probs):  # a made-up category column, e.g. which lab measured the wine
    df = df.copy()
    df["batch"] = rng.choice(["A", "B", "C"], len(df), p=probs)
    return df


def shifted(kind, size, seed, n):
    rng = np.random.default_rng(seed + 10_000)
    old, new = halves(seed, n)
    old = add_batch(old, rng, [0.5, 0.3, 0.2])
    new_probs = [0.5 - size, 0.3, 0.2 + size] if kind == "category" else [0.5, 0.3, 0.2]
    new = add_batch(new, rng, new_probs)
    sd = WINE["alcohol"].std()
    if kind == "mean":  # alcohol moves up by size standard deviations
        new["alcohol"] = new["alcohol"] + size * sd
    elif kind == "spread":  # alcohol spreads out around its average by a factor of 1 + size
        m = new["alcohol"].mean()
        new["alcohol"] = m + (new["alcohol"] - m) * (1 + size)
    elif kind == "correlation":  # alcohol stops following density in a share of rows; each column alone is unchanged
        k = int(round(size * n))
        rows = rng.choice(n, k, replace=False)
        new.loc[rows, "alcohol"] = rng.permutation(new.loc[rows, "alcohol"].to_numpy())
    target = "batch" if kind == "category" else "alcohol"
    t, s = check_drift(old, new)
    changed = t.set_index("column")["changed"]
    others = changed.drop(target)
    return {
        "kind": kind, "size": size, "n": n, "seed": seed,
        "verdict": s["drift"],
        "target_column": bool(changed[target]),
        "other_columns": bool(others.any()),
        "classifier": bool(s["classifier_changed"]),
        "mmd": bool(s["mmd_changed"]),
    }


SHIFTS = {
    "mean": [0.1, 0.2, 0.3, 0.5],
    "spread": [0.1, 0.2, 0.3, 0.5],
    "correlation": [0.25, 0.5, 0.75, 1.0],
    "category": [0.05, 0.1, 0.15, 0.2],
}


def bike_case():  # a real gradual shift: daily bike rentals in 2011 vs 2012
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import train_test_split
    day = pd.read_csv(DATA / "bike_day.csv")
    inputs = ["season", "mnth", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
    old, new = day[day.yr == 0], day[day.yr == 1]
    t, s = check_drift(old[inputs], new[inputs])
    t.to_csv(OUT / "bike_results.csv", index=False)
    tr, te = train_test_split(old, test_size=0.3, random_state=42)
    model = RandomForestRegressor(random_state=42).fit(tr[inputs], tr["cnt"])
    t2, s2 = check_drift(old[inputs + ["cnt"]], new[inputs + ["cnt"]])  # with the target column added
    summary = {
        "rows_old": len(old), "rows_new": len(new),
        "columns_changed": s["columns_changed"], "columns_total": s["columns_total"],
        "classifier_auc": s["classifier_auc"], "classifier_p_adjusted": s["classifier_p_adjusted"],
        "mmd_p_adjusted": s["mmd_p_adjusted"], "drift": s["drift"],
        "mae_old_holdout": mean_absolute_error(te["cnt"], model.predict(te[inputs])),
        "mae_new": mean_absolute_error(new["cnt"], model.predict(new[inputs])),
        "mean_cnt_old": old["cnt"].mean(), "mean_cnt_new": new["cnt"].mean(),
        "cnt_flagged_when_included": bool(t2.set_index("column").loc["cnt", "changed"]),
    }
    pd.Series(summary).to_csv(OUT / "bike_summary.csv", header=["value"])
    print(t.round(4).to_string(index=False))
    print(pd.Series(summary))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("bike", "all"):
        bike_case()
    if what in ("null", "all"):
        rows = Parallel(n_jobs=JOBS)(delayed(null_run)(s, n) for n in SIZES + [2449] for s in range(REPS_NULL))
        null = pd.DataFrame(rows)
        null.to_csv(OUT / "null_runs.csv", index=False)
        print(null.groupby("n").mean(numeric_only=True).drop(columns="seed").round(3).T)
    if what in ("power", "all"):
        jobs = [(k, sz, s, n) for k, szs in SHIFTS.items() for sz in szs for n in SIZES for s in range(REPS_POWER)]
        rows = Parallel(n_jobs=JOBS)(delayed(shifted)(*j) for j in jobs)
        power = pd.DataFrame(rows)
        power.to_csv(OUT / "power_runs.csv", index=False)
        print(power.groupby(["kind", "size", "n"]).mean(numeric_only=True).drop(columns="seed").round(2))
