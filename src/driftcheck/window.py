import json
import threading
import tkinter as tk
from tkinter import filedialog, ttk
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from driftcheck.engine import check_drift

# colours and fonts in one place, so the look is easy to change
BG="#F4F6FA"
CARD="#FFFFFF"
NAVY="#1F2A44"
BLUE="#257DE0"
ORANGE="#F47230"
RED="#C0392B"
GREEN="#1E8449"
TEXT="#1F1F1F"
MUTED="#6B7280"
LINE="#E3E7EE"
FONT=("Segoe UI", 10)
SMALL=("Segoe UI", 9)
BOLD=("Segoe UI Semibold", 10)
BIG=("Segoe UI Semibold", 22)
TITLE=("Segoe UI Semibold", 18)

old_file=""
new_file=""
answer=None           # the background worker drops its results here
error_message=None    # ...or the error, if the files couldn't be read
last_table=None       # latest results, kept for the save buttons
last_summary=None


def card(parent):  # a white box with a thin grey border
	return tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightcolor=LINE, highlightthickness=1)


def pick_old():
	global old_file
	path=filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
	if path:  # nothing happens if they pressed Cancel
		old_file=path
		old_label.config(text=path.split("/")[-1], fg=TEXT)


def pick_new():
	global new_file
	path=filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
	if path:
		new_file=path
		new_label.config(text=path.split("/")[-1], fg=TEXT)


def run():
	if old_file=="" or new_file=="":
		status_label.config(text="Choose both files first", fg=RED)
		return
	status_label.config(text="Checking... this takes a few seconds", fg=MUTED)
	run_button.state(["disabled"])  # so nobody starts it twice
	progress.config(mode="indeterminate")  # a moving bar while it works
	progress.start(12)
	threading.Thread(target=work, daemon=True).start()  # maths in the background, so the window doesn't freeze
	window.after(200, check_if_done)


def work():  # runs in the background, never touches the window
	global answer, error_message
	try:
		answer=check_drift(old_file, new_file)
	except Exception as e:
		error_message=str(e)


def check_if_done():  # the window checks every 0.2 s whether the results (or an error) arrived
	global answer, error_message, old_df, new_df, last_table, last_summary
	if error_message is not None:
		progress.stop()
		progress.config(mode="determinate", value=0)
		run_button.state(["!disabled"])
		status_label.config(text="Could not read the files: "+error_message, fg=RED)
		error_message=None
		return
	if answer is None:
		window.after(200, check_if_done)
		return
	last_table, last_summary=answer
	answer=None
	old_df=pd.read_csv(old_file)  # the raw values, needed for the charts
	new_df=pd.read_csv(new_file)
	progress.stop()
	progress.config(mode="determinate", value=100)  # a full bar = finished
	run_button.state(["!disabled"])
	status_label.config(text="Done. Click a column to see its chart.", fg=MUTED)
	show_results(last_table, last_summary)


def show_results(table, summary):
	top=max(summary["importance"], key=summary["importance"].get)  # the column the classifier used most (region_Beirut counts as region)
	for col in table["column"]:
		if top==col or top.startswith(str(col)+"_"):
			top=col

	# a symbol as well as a colour, so it doesn't rely on colour alone
	if summary["drift"]:
		verdict_label.config(text="⚠  Drift detected", fg=RED)
		verdict_detail.config(text=f"The new data looks different from the old data. Biggest giveaway: {top}.")
	else:
		verdict_label.config(text="✓  No drift detected", fg=GREEN)
		verdict_detail.config(text="The new data looks like the old data. Your model should still be safe to use.")

	changed=summary["columns_changed"]
	tile_columns.config(text=f"{changed} / {summary['columns_total']}", fg=RED if changed else GREEN)
	tile_auc.config(text=f"{summary['classifier_auc']:.3f}", fg=RED if summary["classifier_changed"] else GREEN)
	tile_auc_hint.config(text=f"p = {summary['classifier_p_adjusted']:.3f} after correction; 0.5 = can't tell apart")
	tile_mmd.config(text=f"{summary['mmd_p_adjusted']:.3f}", fg=RED if summary["mmd_changed"] else GREEN)

	for row in results.get_children():
		results.delete(row)
	for _, r in table.sort_values("psi", ascending=False).iterrows():  # biggest change first
		results.insert("", "end",
			values=(r["column"], r["test"], f"{r['p_adjusted']:.4f}", change_size(r), direction(r),
				"⚠ Yes" if r["changed"] else "No"),  # a symbol too, so a drifted row stands out even when selected
			tags=("drift",) if r["changed"] else ("ok",))


def change_size(r):  # PSI in words; a PSI that random splits of files this size also reach is shown as "by chance"
	if r["psi"]<=r["psi_chance"]:
		return f"by chance ({r['psi']:.2f})"
	return f"{r['size']} ({r['psi']:.2f})"


def direction(r):  # which way a number column moved, in words
	if pd.isna(r["old_mean"]):
		return "-"
	if r["size"]=="small" and not r["changed"]:
		return "no real change"
	return "↑ higher" if r["new_mean"]>r["old_mean"] else "↓ lower"


def empty_chart():  # what the chart area shows before anything is clicked
	figure.clear()
	ax=figure.add_subplot(111)
	ax.text(0.5, 0.5, "Click a column in the table\nto compare old and new", ha="center", va="center", color=MUTED, fontsize=10)
	ax.axis("off")
	canvas.draw()


def show_chart(event):  # runs when a row in the table is clicked
	picked=results.selection()
	if not picked:
		return
	col=results.item(picked[0], "values")[0]
	old=old_df[col].dropna()
	new=new_df[col].dropna()

	figure.clear()
	ax=figure.add_subplot(111)
	if pd.api.types.is_numeric_dtype(old):
		bins=np.histogram_bin_edges(pd.concat([old, new]), bins=30)  # both years share the same 30 bars; each gets a light fill and an outline
		for values, color, name in ((old, BLUE, "old"), (new, ORANGE, "new")):
			ax.hist(values, bins=bins, density=True, color=color, alpha=0.25)
			ax.hist(values, bins=bins, density=True, histtype="step", color=color, linewidth=1.8, label=name)
			ax.axvline(values.mean(), color=color, linestyle="--", linewidth=1.5, label=f"{name} average: {values.mean():,.4g}")  # dashed line at each average
		ax.set_yticks([])  # only the shapes matter, not the heights
		word="higher" if new.mean()>old.mean() else "lower"
		col=f"{col}: new values {word} on average"
	else:
		# text column: each category's share, side by side
		both=pd.DataFrame({"old": old.value_counts(normalize=True), "new": new.value_counts(normalize=True)}).fillna(0)
		both.plot.bar(ax=ax, color=[BLUE, ORANGE], rot=0, width=0.75)
		ax.set_ylabel("share", color=MUTED)
	ax.set_title(col, loc="left", fontsize=11, color=TEXT)
	for side in ("top", "right", "left"):
		ax.spines[side].set_visible(False)
	ax.spines["bottom"].set_color(LINE)
	ax.tick_params(colors=MUTED, labelsize=8)
	ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))  # under the chart, so it never covers the bars
	figure.tight_layout()
	canvas.draw()


def save_json():
	if last_table is None:
		status_label.config(text="Run a check first", fg=RED)
		return
	path=filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
	if path=="":
		return
	report={  # float() turns numpy numbers into plain ones that JSON accepts
		"old_file": old_file,
		"new_file": new_file,
		"seed": 42,
		"columns": last_table.to_dict(orient="records"),
		"correction": last_summary["correction"],
		"alpha": last_summary["alpha"],
		"drift": last_summary["drift"],
		"columns_changed": last_summary["columns_changed"],
		"classifier_auc": float(last_summary["classifier_auc"]),
		"classifier_p_adjusted": float(last_summary["classifier_p_adjusted"]),
		"mmd_p_value": float(last_summary["mmd_p"]),
		"mmd_p_adjusted": float(last_summary["mmd_p_adjusted"]),
		"importance": {k: float(v) for k, v in last_summary["importance"].items()},
	}
	with open(path, "w") as f:
		json.dump(report, f, indent=2, default=str)
	status_label.config(text="Saved "+path.split("/")[-1], fg=GREEN)


def save_script():
	if last_table is None:
		status_label.config(text="Run a check first", fg=RED)
		return
	path=filedialog.asksaveasfilename(defaultextension=".py", filetypes=[("Python files", "*.py")])
	if path=="":
		return
	# {old_file!r} puts the real path in, with quotes around it
	with open(path, "w") as f:
		f.write(f'''# Repeats the analysis made in Driftcheck
from driftcheck.engine import check_drift

table, summary=check_drift({old_file!r}, {new_file!r})
print(table.round(4).to_string(index=False))
print("Classifier AUC:", round(summary["classifier_auc"], 3))
print("MMD p-value:", round(summary["mmd_p"], 4))
print("Verdict:", "drift" if summary["drift"] else "no drift")
''')
	status_label.config(text="Saved "+path.split("/")[-1], fg=GREEN)


# ---------- building the window ----------
window=tk.Tk()
window.title("Driftcheck")
window.geometry("1440x800")
window.minsize(1100, 680)
window.configure(bg=BG)

style=ttk.Style()  # "clam" is the ttk theme that lets us change colours freely
style.theme_use("clam")
style.configure("Accent.TButton", background=BLUE, foreground="white", font=BOLD, borderwidth=0, padding=(14, 9))
style.map("Accent.TButton", background=[("disabled", "#A9C6EE"), ("active", "#1C66BA")])
style.configure("Plain.TButton", background=CARD, foreground=TEXT, font=FONT, bordercolor=LINE, padding=(12, 7))
style.map("Plain.TButton", background=[("active", "#EEF2F8")])
style.configure("Treeview", font=FONT, rowheight=30, background=CARD, fieldbackground=CARD, borderwidth=0)
style.configure("Treeview.Heading", font=BOLD, background="#EEF2F8", foreground=TEXT, relief="flat", padding=(6, 6))
style.map("Treeview", background=[("selected", "#DCE9FB")], foreground=[])  # no colour for selected text, so red rows stay red
style.configure("TProgressbar", troughcolor=LINE, background=BLUE, borderwidth=0, thickness=6)

header=tk.Frame(window, bg=NAVY, height=74)  # dark header bar
header.pack(fill="x")
header.pack_propagate(False)  # keeps the height fixed
tk.Label(header, text="Driftcheck", font=TITLE, fg="white", bg=NAVY).pack(anchor="w", padx=24, pady=(12, 0))
tk.Label(header, text="Has your data changed since your model was trained?", font=FONT, fg="#B8C2D9", bg=NAVY).pack(anchor="w", padx=24)

body=tk.Frame(window, bg=BG)
body.pack(fill="both", expand=True, padx=20, pady=20)

left=card(body)  # left side: the steps
left.pack(side="left", fill="y")
steps=tk.Frame(left, bg=CARD)
steps.pack(fill="both", expand=True, padx=20, pady=20)

tk.Label(steps, text="STEP 1", font=SMALL, fg=MUTED, bg=CARD).pack(anchor="w")
tk.Label(steps, text="Old data (what the model learned from)", font=BOLD, fg=TEXT, bg=CARD).pack(anchor="w")
ttk.Button(steps, text="Choose file...", style="Plain.TButton", command=pick_old).pack(fill="x", pady=(8, 4))
old_label=tk.Label(steps, text="No file chosen", font=SMALL, fg=MUTED, bg=CARD)
old_label.pack(anchor="w", pady=(0, 18))

tk.Label(steps, text="STEP 2", font=SMALL, fg=MUTED, bg=CARD).pack(anchor="w")
tk.Label(steps, text="New data (what's coming in now)", font=BOLD, fg=TEXT, bg=CARD).pack(anchor="w")
ttk.Button(steps, text="Choose file...", style="Plain.TButton", command=pick_new).pack(fill="x", pady=(8, 4))
new_label=tk.Label(steps, text="No file chosen", font=SMALL, fg=MUTED, bg=CARD)
new_label.pack(anchor="w", pady=(0, 18))

tk.Label(steps, text="STEP 3", font=SMALL, fg=MUTED, bg=CARD).pack(anchor="w")
run_button=ttk.Button(steps, text="Check for drift", style="Accent.TButton", command=run)
run_button.pack(fill="x", pady=(8, 8))
progress=ttk.Progressbar(steps, mode="determinate", value=0)  # empty until a check starts
progress.pack(fill="x")
status_label=tk.Label(steps, text="", font=SMALL, fg=MUTED, bg=CARD, wraplength=240, justify="left")
status_label.pack(anchor="w", pady=(6, 0))

tk.Frame(steps, bg=LINE, height=1).pack(fill="x", pady=20)  # thin divider line

tk.Label(steps, text="SAVE", font=SMALL, fg=MUTED, bg=CARD).pack(anchor="w")
ttk.Button(steps, text="Save report (JSON)", style="Plain.TButton", command=save_json).pack(fill="x", pady=(8, 6))
ttk.Button(steps, text="Save as Python script", style="Plain.TButton", command=save_script).pack(fill="x")
tk.Label(steps, text="Every check uses the same random seed (42),\nso the same files always give the same results.",
	font=SMALL, fg=MUTED, bg=CARD, justify="left").pack(side="bottom", anchor="w")

right=tk.Frame(body, bg=BG)  # right side: the results
right.pack(side="left", fill="both", expand=True, padx=(20, 0))

verdict_card=card(right)
verdict_card.pack(fill="x")
verdict_label=tk.Label(verdict_card, text="Choose two files and press Check for drift", font=("Segoe UI Semibold", 16), fg=MUTED, bg=CARD)
verdict_label.pack(anchor="w", padx=20, pady=(16, 2))
verdict_detail=tk.Label(verdict_card, text="The results will appear here.", font=FONT, fg=MUTED, bg=CARD)
verdict_detail.pack(anchor="w", padx=20, pady=(0, 16))

tiles=tk.Frame(right, bg=BG)
tiles.pack(fill="x", pady=16)


def make_tile(caption, hint):  # a big number + caption + hint; returns the number and hint labels so they can be updated
	t=card(tiles)
	t.pack(side="left", fill="x", expand=True, padx=(0, 12))
	value=tk.Label(t, text="-", font=BIG, fg=MUTED, bg=CARD)
	value.pack(anchor="w", padx=16, pady=(12, 0))
	tk.Label(t, text=caption, font=BOLD, fg=TEXT, bg=CARD).pack(anchor="w", padx=16)
	note=tk.Label(t, text=hint, font=SMALL, fg=MUTED, bg=CARD)
	note.pack(anchor="w", padx=16, pady=(0, 12))
	return value, note


tile_columns, _=make_tile("Columns changed", "KS / chi-square, after Holm correction")
tile_auc, tile_auc_hint=make_tile("Classifier AUC", "0.5 = can't tell apart")
tile_mmd, _=make_tile("MMD p-value", "after correction; below 0.05 = whole rows changed")

bottom=tk.Frame(right, bg=BG)  # table and chart side by side
bottom.pack(fill="both", expand=True)

table_card=card(bottom)
table_card.pack(side="left", fill="both", expand=True)
tk.Label(table_card, text="Columns", font=BOLD, fg=TEXT, bg=CARD).pack(anchor="w", padx=16, pady=(12, 6))
table_box=tk.Frame(table_card, bg=CARD)
table_box.pack(fill="both", expand=True, padx=16, pady=(0, 16))
columns=("column", "test", "p_value", "size", "direction", "drift")
results=ttk.Treeview(table_box, columns=columns, show="headings", height=8)
for c, title, width in zip(columns, ("Column", "Test", "p (adj.)", "Change (PSI)", "Direction", "Drift"), (120, 50, 85, 140, 115, 65)):
	results.heading(c, text=title)
	results.column(c, width=width, anchor="w" if c=="column" else "center")
results.tag_configure("drift", foreground=RED)  # drifted rows in red
results.tag_configure("ok", foreground=TEXT)
scroll=ttk.Scrollbar(table_box, orient="vertical", command=results.yview)
results.configure(yscrollcommand=scroll.set)
results.pack(side="left", fill="both", expand=True)
scroll.pack(side="right", fill="y")
results.bind("<<TreeviewSelect>>", show_chart)  # clicking a row draws its chart

chart_card=card(bottom)
chart_card.pack(side="left", fill="both", padx=(16, 0))
tk.Label(chart_card, text="Old vs new", font=BOLD, fg=TEXT, bg=CARD).pack(anchor="w", padx=16, pady=(12, 0))
figure=Figure(figsize=(4.6, 3.4), dpi=100, facecolor=CARD)
canvas=FigureCanvasTkAgg(figure, master=chart_card)
canvas.get_tk_widget().pack(padx=10, pady=(0, 10))
empty_chart()

window.mainloop()
