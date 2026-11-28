"""Case studies for the driftcheck paper.

1. Wine quality: model built on red wine, applied to white wine (domain shift).
2. Auto MPG: cars from 1970-76 vs 1977-82 (change over time).
3. Control: two random halves of the white wine data (should show no drift).

For each case: driftcheck results table, JSON report, reproducible script,
PSI chart, distribution plots of the most drifted features, and a check of
how much a model trained on the reference data loses on the new data.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split

import json

from driftcheck import check_drift

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SEED = 42

# Palette (validated): blue = reference, orange = new data
REF_C, CUR_C = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def psi_chart(table, title, path):
    df = table.sort_values("psi")
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(df) + 1.0))
    ax.barh(df["column"], df["psi"], color=REF_C, height=0.6, edgecolor="white", linewidth=1)
    thr = 0.2
    ax.axvline(thr, color=INK2, linewidth=1, linestyle="--")
    ax.set_ylim(-0.6, len(df) + 0.1)
    ax.text(thr, len(df) - 0.35, f" drift threshold ({thr})", color=INK2, fontsize=8, va="center")
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def dist_grid(ref, cur, features, labels, title, path):
    n = len(features)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.1 * rows), squeeze=False)
    for ax, f in zip(axes.flat, features):
        a, b = ref[f].dropna(), cur[f].dropna()
        if pd.api.types.is_numeric_dtype(a):
            bins = np.histogram_bin_edges(pd.concat([a, b]), bins=30)
            ax.hist(a, bins=bins, density=True, color=REF_C, alpha=0.25)
            ax.hist(a, bins=bins, density=True, histtype="step", color=REF_C, linewidth=1.5, label=labels[0])
            ax.hist(b, bins=bins, density=True, color=CUR_C, alpha=0.25)
            ax.hist(b, bins=bins, density=True, histtype="step", color=CUR_C, linewidth=1.5, label=labels[1])
            ax.set_yticks([])
        else:
            pa = a.astype(str).value_counts(normalize=True)
            pb = b.astype(str).value_counts(normalize=True)
            cats = sorted(set(pa.index) | set(pb.index))
            x = np.arange(len(cats))
            ax.bar(x - 0.2, [pa.get(c, 0) for c in cats], 0.38, color=REF_C, label=labels[0])
            ax.bar(x + 0.2, [pb.get(c, 0) for c in cats], 0.38, color=CUR_C, label=labels[1])
            ax.set_xticks(x, cats)
            ax.set_ylabel("share")
        ax.set_title(f, fontsize=9, loc="left")
        ax.grid(axis="y", visible=False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    handles, lbls = axes.flat[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles, lbls, loc="upper right", ncol=2, fontsize=8, bbox_to_anchor=(1, 0.985))
    fig.suptitle(title, x=0.01, y=0.985, ha="left", va="top", fontsize=10, color=INK)
    fig.savefig(path)
    plt.close(fig)


def save_case(name, ref, cur, title, labels, impact):
    ref_path, cur_path = OUT / f"{name}_reference.csv", OUT / f"{name}_current.csv"
    ref.to_csv(ref_path, index=False)
    cur.to_csv(cur_path, index=False)
    table, summary = check_drift(ref_path, cur_path)
    table = table.sort_values("psi", ascending=False).reset_index(drop=True)
    table.to_csv(OUT / f"{name}_results.csv", index=False)
    report = {
        "reference_file": ref_path.name,
        "current_file": cur_path.name,
        "seed": 42,
        "columns": table.to_dict(orient="records"),
        "classifier_auc": float(summary["classifier_auc"]),
        "mmd_p_value": float(summary["mmd_p"]),
        "importance": {k: float(v) for k, v in summary["importance"].items()},
    }
    (OUT / f"{name}_report.json").write_text(json.dumps(report, indent=2, default=str))
    (OUT / f"{name}_reproduce.py").write_text(
        "from driftcheck import check_drift\n\n"
        f"table, summary = check_drift({ref_path.name!r}, {cur_path.name!r})\n"
        "print(table.round(4).to_string(index=False))\n"
        "print('Classifier AUC:', round(summary['classifier_auc'], 3))\n"
        "print('MMD p-value:', round(summary['mmd_p'], 4))\n"
    )
    psi_chart(table, f"{title}: shift per feature", OUT / f"{name}_psi.png")
    top = table["column"].head(6).tolist()
    dist_grid(ref, cur, top, labels, f"{title}: most shifted features", OUT / f"{name}_distributions.png")
    return {
        "case": name,
        "n_reference": len(ref),
        "n_current": len(cur),
        "features": len(table),
        "drifted": int(table["changed"].sum()),
        "drifted_names": ", ".join(table.loc[table["changed"], "column"]),
        "mmd_p": round(summary["mmd_p"], 4),
        "classifier_auc": round(summary["classifier_auc"], 3),
        **impact,
    }


def wine():
    red = pd.read_csv(DATA / "winequality-red.csv")
    white = pd.read_csv(DATA / "winequality-white.csv", sep=";")
    feats = [c for c in red.columns if c != "quality"]
    # Impact: classify good wine (quality >= 6), trained on red only
    tr, te = train_test_split(red, test_size=0.3, random_state=SEED, stratify=red["quality"] >= 6)
    m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(tr[feats], tr["quality"] >= 6)
    acc_ref = accuracy_score(te["quality"] >= 6, m.predict(te[feats]))
    acc_cur = accuracy_score(white["quality"] >= 6, m.predict(white[feats]))
    impact = {
        "model": "random forest, good wine (quality>=6)",
        "metric": "accuracy",
        "score_reference_holdout": round(acc_ref, 3),
        "score_new_data": round(acc_cur, 3),
    }
    return save_case("wine", red[feats], white[feats], "Red vs white wine", ("red (reference)", "white (new)"), impact)


def mpg():
    df = pd.read_csv(DATA / "mpg.csv").dropna()
    feats = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "origin"]
    old, new = df[df.model_year <= 76], df[df.model_year >= 77]
    x_old = pd.get_dummies(old[feats], columns=["origin"])
    x_new = pd.get_dummies(new[feats], columns=["origin"]).reindex(columns=x_old.columns, fill_value=0)
    xtr, xte, ytr, yte = train_test_split(x_old, old["mpg"], test_size=0.3, random_state=SEED)
    m = RandomForestRegressor(n_estimators=300, random_state=SEED).fit(xtr, ytr)
    impact = {
        "model": "random forest regression of fuel economy (mpg)",
        "metric": "mean absolute error (mpg)",
        "score_reference_holdout": round(mean_absolute_error(yte, m.predict(xte)), 2),
        "score_new_data": round(mean_absolute_error(new["mpg"], m.predict(x_new)), 2),
    }
    return save_case("mpg", old[feats], new[feats], "Cars 1970-76 vs 1977-82", ("1970-76 (reference)", "1977-82 (new)"), impact)


def control():
    white = pd.read_csv(DATA / "winequality-white.csv", sep=";").drop(columns="quality")
    a = white.sample(frac=0.5, random_state=SEED)
    b = white.drop(a.index)
    impact = {"model": "none", "metric": "", "score_reference_holdout": "", "score_new_data": ""}
    return save_case("control", a, b, "White wine, two random halves", ("half A", "half B"), impact)


if __name__ == "__main__":
    rows = [wine(), mpg(), control()]
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.T.to_string())
