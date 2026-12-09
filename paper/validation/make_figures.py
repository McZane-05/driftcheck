"""Turns the validation runs into the tables and the power figure used in the paper."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).parent / "results"
null = pd.read_csv(OUT / "null_runs.csv")
power = pd.read_csv(OUT / "power_runs.csv")

# false alarms on unchanged data, in % of 200 splits
cols = {
    "v020_col_p": "v0.2.0: any column p < 0.05",
    "v020_col_psi": "v0.2.0: any column PSI > 0.2",
    "v020_classifier": "v0.2.0: CV AUC > 0.6",
    "v020_mmd": "v0.2.0: MMD p < 0.05",
    "v020_verdict": "v0.2.0: overall verdict",
    "none_columns": "v0.3.0, no correction: any column",
    "none_verdict": "v0.3.0, no correction: overall verdict",
    "holm_columns": "v0.3.0, Holm: any column",
    "holm_classifier": "v0.3.0, Holm: classifier",
    "holm_mmd": "v0.3.0, Holm: MMD",
    "holm_verdict": "v0.3.0, Holm: overall verdict",
    "bh_verdict": "v0.3.0, BH: overall verdict",
}
table = (null.groupby("n")[list(cols)].mean() * 100).round(1).T.rename(index=cols)
table.to_csv(OUT / "false_alarms.csv")
print(table.to_string())
print("\nmean held-out AUC on null data:", null.groupby("n")["auc_v030"].mean().round(3).to_dict())
print("mean CV AUC (v0.2.0) on null data:", null.groupby("n")["v020_auc"].mean().round(3).to_dict())

# detection power
summary = power.groupby(["kind", "size", "n"])[["verdict", "target_column", "other_columns", "classifier", "mmd"]].mean().mul(100).round(0)
summary.to_csv(OUT / "power_summary.csv")
print(summary.to_string())

labels = {
    "mean": ("Mean shift of alcohol", "shift (in standard deviations)"),
    "spread": ("Spread of alcohol", "spread increase (fraction)"),
    "correlation": ("Alcohol–density link broken", "share of rows shuffled"),
    "category": ("Category mix", "share moved from A to C"),
}
colors = {100: "#9DC3F0", 300: "#257DE0", 1000: "#173F73"}
fig, axes = plt.subplots(1, 4, figsize=(10, 2.8), dpi=300, sharey=True)
for ax, kind in zip(axes, labels):
    d = power[power.kind == kind].groupby(["n", "size"])["verdict"].mean().mul(100)
    for n in sorted(power.n.unique()):
        s = d.loc[n]
        ax.plot(s.index, s.values, marker="o", ms=3.5, lw=1.8, color=colors[n], label=f"n = {n}")
    ax.set_title(labels[kind][0], fontsize=9, loc="left")
    ax.set_xlabel(labels[kind][1], fontsize=8)
    ax.set_ylim(-3, 103)
    ax.axhline(5, color="#999999", lw=0.8, ls=":")
    ax.grid(color="#e7e7e7", lw=0.6)
    ax.tick_params(labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("drift detected (% of 100 runs)", fontsize=8)
handles, names = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.legend(handles, [f"{x.split()[-1]} rows per file" for x in names], frameon=False, fontsize=8, loc="lower center", ncol=3)
fig.savefig(OUT / "power_curves.png", bbox_inches="tight", facecolor="white")
