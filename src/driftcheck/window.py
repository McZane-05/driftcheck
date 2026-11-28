import json                                                   # saves the results report as a JSON file
import threading                                              # runs the maths in the background so the window doesn't freeze
import tkinter as tk                                          # Python's built-in window toolkit
from tkinter import filedialog, ttk                           # filedialog = Open/Save boxes; ttk = nicer buttons, table, progress bar
import numpy as np                                            # used to give old and new the same chart bars
import pandas as pd                                           # reads CSV files, needed for the charts
from matplotlib.figure import Figure                          # an empty sheet to draw a chart on
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg   # a frame that puts a matplotlib chart inside a tkinter window
from driftcheck.engine import check_drift                     # borrow the boss function from engine.py

# ---------- colours and fonts, all in one place so the design is easy to change ----------
BG="#F4F6FA"                                                  # light grey page background
CARD="#FFFFFF"                                                # white cards
NAVY="#1F2A44"                                                # dark header bar
BLUE="#257DE0"                                                # main colour: buttons and "old" data
ORANGE="#F47230"                                              # "new" data in charts
RED="#C0392B"                                                 # drift found
GREEN="#1E8449"                                               # no drift
TEXT="#1F1F1F"                                                # normal text
MUTED="#6B7280"                                               # grey text for hints and captions
LINE="#E3E7EE"                                                # thin card borders
FONT=("Segoe UI", 10)                                         # normal text font (the standard Windows font)
SMALL=("Segoe UI", 9)                                         # small captions
BOLD=("Segoe UI Semibold", 10)                                # bold-ish text
BIG=("Segoe UI Semibold", 22)                                 # big numbers in the tiles
TITLE=("Segoe UI Semibold", 18)                               # app title

old_file=""                                                   # path of the old CSV; empty until the user picks one
new_file=""                                                   # path of the new CSV
answer=None                                                   # box where the background worker puts its results; None = not ready
error_message=None                                            # box for an error, if the maths fails (for example a broken file)
last_table=None                                               # the latest per-column results, kept for saving
last_summary=None                                             # the latest whole-table results, kept for saving


def card(parent):                                             # makes a white box with a thin grey border
	return tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightthickness=1)


def pick_old():                                               # runs when the first "Choose file" is clicked
	global old_file                                           # we change the old_file variable that lives outside this function
	path=filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])   # open the Windows file picker, showing only CSV files
	if path:                                                  # only if the user actually picked something (not Cancel)
		old_file=path
		old_label.config(text=path.split("/")[-1], fg=TEXT)   # show just the file name, in normal dark text


def pick_new():                                               # runs when the second "Choose file" is clicked
	global new_file
	path=filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
	if path:
		new_file=path
		new_label.config(text=path.split("/")[-1], fg=TEXT)


def run():                                                    # runs when "Check for drift" is clicked
	if old_file=="" or new_file=="":                          # if either file is missing...
		status_label.config(text="Choose both files first", fg=RED)   # ...say so in red
		return                                                # and stop here
	status_label.config(text="Checking... this takes a few seconds", fg=MUTED)
	run_button.state(["disabled"])                            # grey out the button so nobody starts it twice
	progress.start(12)                                        # start the moving progress bar
	threading.Thread(target=work, daemon=True).start()        # start a background worker that runs work()
	window.after(200, check_if_done)                          # in 0.2 seconds, check whether the results are ready


def work():                                                   # the background worker's job; it never touches the window
	global answer, error_message
	try:                                                      # try to do the maths...
		answer=check_drift(old_file, new_file)                # ...and put the results in the box
	except Exception as e:                                    # if anything goes wrong (bad file, wrong format)...
		error_message=str(e)                                  # ...keep the error text instead of crashing


def check_if_done():                                          # the window checks the boxes every 0.2 seconds
	global answer, error_message, old_df, new_df, last_table, last_summary
	if error_message is not None:                             # the maths failed?
		progress.stop()                                       # stop the progress bar
		run_button.state(["!disabled"])                       # turn the button back on
		status_label.config(text="Could not read the files: "+error_message, fg=RED)   # show what went wrong
		error_message=None                                    # empty the error box for next time
		return
	if answer is None:                                        # not ready yet?
		window.after(200, check_if_done)                      # check again in 0.2 seconds
		return                                                # the window stays free meanwhile
	table, summary=answer                                     # results are ready: take them out of the box
	answer=None                                               # empty the box for the next run
	last_table=table                                          # remember the results for saving
	last_summary=summary
	old_df=pd.read_csv(old_file)                              # read the actual old values, for the charts
	new_df=pd.read_csv(new_file)                              # read the actual new values
	progress.stop()                                           # stop the progress bar
	run_button.state(["!disabled"])                           # turn the button back on
	status_label.config(text="Done. Click a column to see its chart.", fg=MUTED)
	show_results(table, summary)                              # fill in the verdict, tiles and table


def show_results(table, summary):                             # puts all the results on screen
	drift=summary["columns_changed"]>0 or summary["classifier_changed"] or summary["mmd_changed"]   # drift if any test says so

	top=max(summary["importance"], key=summary["importance"].get)   # the column the classifier relied on most
	for col in table["column"]:                               # region_Beirut should be shown as just "region"
		if top==col or top.startswith(str(col)+"_"):
			top=col

	if drift:                                                 # big verdict line at the top
		verdict_label.config(text="⚠  Drift detected", fg=RED)   # warning sign + text, never colour alone
		verdict_detail.config(text=f"The new data looks different from the old data. Biggest giveaway: {top}.")
	else:
		verdict_label.config(text="✓  No drift detected", fg=GREEN)   # tick sign + text
		verdict_detail.config(text="The new data looks like the old data. Your model should still be safe to use.")

	changed=summary["columns_changed"]                        # fill the three number tiles
	tile_columns.config(text=f"{changed} / {summary['columns_total']}", fg=RED if changed else GREEN)
	tile_auc.config(text=f"{summary['classifier_auc']:.3f}", fg=RED if summary["classifier_changed"] else GREEN)
	tile_mmd.config(text=f"{summary['mmd_p']:.3f}", fg=RED if summary["mmd_changed"] else GREEN)

	for row in results.get_children():                        # remove the old rows from the table
		results.delete(row)
	for _, r in table.sort_values("psi", ascending=False).iterrows():   # biggest change first
		results.insert("", "end",
			values=(r["column"], r["test"], f"{r['p_value']:.4f}", f"{r['psi']:.3f}", "Yes" if r["changed"] else "No"),
			tags=("drift",) if r["changed"] else ("ok",))     # the tag decides the row's colour (set further down)


def empty_chart():                                            # the chart area before anything is clicked
	figure.clear()
	ax=figure.add_subplot(111)
	ax.text(0.5, 0.5, "Click a column in the table\nto compare old and new", ha="center", va="center", color=MUTED, fontsize=10)
	ax.axis("off")                                            # hide the axes
	canvas.draw()


def show_chart(event):                                        # runs when a row in the table is clicked
	picked=results.selection()                                # which row was clicked
	if not picked:
		return
	col=results.item(picked[0], "values")[0]                  # the first cell of that row = the column name
	old=old_df[col].dropna()                                  # old values of that column, without empty cells
	new=new_df[col].dropna()                                  # new values of that column

	figure.clear()                                            # wipe the previous chart
	ax=figure.add_subplot(111)                                # a fresh drawing area
	if pd.api.types.is_numeric_dtype(old):                    # number column: two histograms on top of each other
		bins=np.histogram_bin_edges(pd.concat([old, new]), bins=30)   # 30 bars covering both years, shared by old and new
		ax.hist(old, bins=bins, density=True, color=BLUE, alpha=0.25)                         # light blue fill
		ax.hist(old, bins=bins, density=True, histtype="step", color=BLUE, linewidth=1.8, label="old")    # blue outline
		ax.hist(new, bins=bins, density=True, color=ORANGE, alpha=0.25)                       # light orange fill
		ax.hist(new, bins=bins, density=True, histtype="step", color=ORANGE, linewidth=1.8, label="new") # orange outline
		ax.set_yticks([])                                     # the exact heights don't matter, only the shapes
	else:                                                     # text column: side-by-side bars of each category's share
		both=pd.DataFrame({"old": old.value_counts(normalize=True), "new": new.value_counts(normalize=True)}).fillna(0)
		both.plot.bar(ax=ax, color=[BLUE, ORANGE], rot=0, width=0.75)
		ax.set_ylabel("share", color=MUTED)
	ax.set_title(col, loc="left", fontsize=11, color=TEXT)    # column name, top left
	for side in ("top", "right", "left"):                     # remove the box around the chart for a cleaner look
		ax.spines[side].set_visible(False)
	ax.spines["bottom"].set_color(LINE)
	ax.tick_params(colors=MUTED, labelsize=8)                 # small grey axis numbers
	ax.legend(frameon=False, fontsize=9)                      # which colour is old and which is new
	figure.tight_layout()                                     # stop labels from being cut off
	canvas.draw()                                             # refresh so the new chart appears


def save_json():                                              # runs when "Save report (JSON)" is clicked
	if last_table is None:
		status_label.config(text="Run a check first", fg=RED)
		return
	path=filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
	if path=="":                                              # user pressed Cancel
		return
	report={                                                  # everything to save, under clear labels
		"old_file": old_file,
		"new_file": new_file,
		"seed": 42,                                           # the fixed random seed, so others can repeat it
		"columns": last_table.to_dict(orient="records"),      # one dictionary per column
		"columns_changed": last_summary["columns_changed"],
		"classifier_auc": float(last_summary["classifier_auc"]),   # plain numbers that JSON accepts
		"mmd_p_value": float(last_summary["mmd_p"]),
		"importance": {k: float(v) for k, v in last_summary["importance"].items()},
	}
	with open(path, "w") as f:
		json.dump(report, f, indent=2, default=str)           # write it as readable JSON
	status_label.config(text="Saved "+path.split("/")[-1], fg=GREEN)


def save_script():                                            # runs when "Save as Python script" is clicked
	if last_table is None:
		status_label.config(text="Run a check first", fg=RED)
		return
	path=filedialog.asksaveasfilename(defaultextension=".py", filetypes=[("Python files", "*.py")])
	if path=="":
		return
	script=f'''# Repeats the analysis made in Drift Checker
from driftcheck.engine import check_drift

table, summary=check_drift({old_file!r}, {new_file!r})
print(table.round(4).to_string(index=False))
print("Classifier AUC:", round(summary["classifier_auc"], 3))
print("MMD p-value:", round(summary["mmd_p"], 4))
'''                                                           # the script's text; {old_file!r} becomes the real path in quotes
	with open(path, "w") as f:
		f.write(script)
	status_label.config(text="Saved "+path.split("/")[-1], fg=GREEN)


# ========== building the window ==========
window=tk.Tk()                                                # create the window
window.title("Drift Checker")                                 # text in the title bar
window.geometry("1280x760")                                   # starting size
window.minsize(1100, 680)                                     # can't be made smaller than this
window.configure(bg=BG)                                       # light grey background

style=ttk.Style()                                             # controls how ttk widgets look
style.theme_use("clam")                                       # a theme that lets us change colours freely
style.configure("Accent.TButton", background=BLUE, foreground="white", font=BOLD, borderwidth=0, padding=(14, 9))   # blue main button
style.map("Accent.TButton", background=[("disabled", "#A9C6EE"), ("active", "#1C66BA")])   # lighter when disabled, darker on hover
style.configure("Plain.TButton", background=CARD, foreground=TEXT, font=FONT, bordercolor=LINE, padding=(12, 7))   # white secondary buttons
style.map("Plain.TButton", background=[("active", "#EEF2F8")])
style.configure("Treeview", font=FONT, rowheight=30, background=CARD, fieldbackground=CARD, borderwidth=0)   # table rows
style.configure("Treeview.Heading", font=BOLD, background="#EEF2F8", foreground=TEXT, relief="flat", padding=(6, 6))   # table headings
style.map("Treeview", background=[("selected", "#DCE9FB")], foreground=[("selected", TEXT)])   # soft blue for the clicked row
style.configure("TProgressbar", troughcolor=LINE, background=BLUE, borderwidth=0, thickness=6)   # thin blue progress bar

# ---------- header bar ----------
header=tk.Frame(window, bg=NAVY, height=74)                   # dark strip across the top
header.pack(fill="x")                                         # stretch it across the full width
header.pack_propagate(False)                                  # keep its height fixed
tk.Label(header, text="Drift Checker", font=TITLE, fg="white", bg=NAVY).pack(anchor="w", padx=24, pady=(12, 0))
tk.Label(header, text="Has your data changed since your model was trained?", font=FONT, fg="#B8C2D9", bg=NAVY).pack(anchor="w", padx=24)

body=tk.Frame(window, bg=BG)                                  # everything under the header
body.pack(fill="both", expand=True, padx=20, pady=20)

# ---------- left side: the steps ----------
left=card(body)                                               # white card on the left
left.pack(side="left", fill="y")
steps=tk.Frame(left, bg=CARD)                                 # inner frame, for padding inside the card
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
run_button=ttk.Button(steps, text="Check for drift", style="Accent.TButton", command=run)   # the main button
run_button.pack(fill="x", pady=(8, 8))
progress=ttk.Progressbar(steps, mode="indeterminate")         # a bar that moves back and forth while working
progress.pack(fill="x")
status_label=tk.Label(steps, text="", font=SMALL, fg=MUTED, bg=CARD, wraplength=240, justify="left")   # short messages
status_label.pack(anchor="w", pady=(6, 0))

tk.Frame(steps, bg=LINE, height=1).pack(fill="x", pady=20)    # thin divider line

tk.Label(steps, text="SAVE", font=SMALL, fg=MUTED, bg=CARD).pack(anchor="w")
ttk.Button(steps, text="Save report (JSON)", style="Plain.TButton", command=save_json).pack(fill="x", pady=(8, 6))
ttk.Button(steps, text="Save as Python script", style="Plain.TButton", command=save_script).pack(fill="x")
tk.Label(steps, text="Every check uses the same random seed (42),\nso the same files always give the same results.",
	font=SMALL, fg=MUTED, bg=CARD, justify="left").pack(side="bottom", anchor="w")

# ---------- right side: the results ----------
right=tk.Frame(body, bg=BG)
right.pack(side="left", fill="both", expand=True, padx=(20, 0))

verdict_card=card(right)                                      # the big answer at the top
verdict_card.pack(fill="x")
verdict_label=tk.Label(verdict_card, text="Choose two files and press Check for drift", font=("Segoe UI Semibold", 16), fg=MUTED, bg=CARD)
verdict_label.pack(anchor="w", padx=20, pady=(16, 2))
verdict_detail=tk.Label(verdict_card, text="The results will appear here.", font=FONT, fg=MUTED, bg=CARD)
verdict_detail.pack(anchor="w", padx=20, pady=(0, 16))

tiles=tk.Frame(right, bg=BG)                                  # a row of three number tiles
tiles.pack(fill="x", pady=16)


def make_tile(caption, hint):                                 # one tile: a big number, a caption and a small hint
	t=card(tiles)
	t.pack(side="left", fill="x", expand=True, padx=(0, 12))
	value=tk.Label(t, text="-", font=BIG, fg=MUTED, bg=CARD)
	value.pack(anchor="w", padx=16, pady=(12, 0))
	tk.Label(t, text=caption, font=BOLD, fg=TEXT, bg=CARD).pack(anchor="w", padx=16)
	tk.Label(t, text=hint, font=SMALL, fg=MUTED, bg=CARD).pack(anchor="w", padx=16, pady=(0, 12))
	return value                                              # we keep the number label so we can change it later


tile_columns=make_tile("Columns changed", "KS / chi-square or PSI flagged them")
tile_auc=make_tile("Classifier AUC", "0.5 = can't tell apart, above 0.6 = drift")
tile_mmd=make_tile("MMD p-value", "below 0.05 = the data changed as a whole")

bottom=tk.Frame(right, bg=BG)                                 # table and chart, side by side
bottom.pack(fill="both", expand=True)

table_card=card(bottom)
table_card.pack(side="left", fill="both", expand=True)
tk.Label(table_card, text="Columns", font=BOLD, fg=TEXT, bg=CARD).pack(anchor="w", padx=16, pady=(12, 6))
table_box=tk.Frame(table_card, bg=CARD)
table_box.pack(fill="both", expand=True, padx=16, pady=(0, 16))
columns=("column", "test", "p_value", "psi", "drift")         # internal names of the table columns
results=ttk.Treeview(table_box, columns=columns, show="headings", height=8)
for c, title, width in zip(columns, ("Column", "Test", "p-value", "PSI", "Drift"), (150, 70, 90, 80, 70)):
	results.heading(c, text=title)                            # visible heading
	results.column(c, width=width, anchor="w" if c=="column" else "center")   # names on the left, numbers centred
results.tag_configure("drift", foreground=RED)                # rows with drift in red text
results.tag_configure("ok", foreground=TEXT)                  # other rows in normal text
scroll=ttk.Scrollbar(table_box, orient="vertical", command=results.yview)   # scrollbar for files with many columns
results.configure(yscrollcommand=scroll.set)
results.pack(side="left", fill="both", expand=True)
scroll.pack(side="right", fill="y")
results.bind("<<TreeviewSelect>>", show_chart)                # when a row is clicked, run show_chart

chart_card=card(bottom)
chart_card.pack(side="left", fill="both", padx=(16, 0))
tk.Label(chart_card, text="Old vs new", font=BOLD, fg=TEXT, bg=CARD).pack(anchor="w", padx=16, pady=(12, 0))
figure=Figure(figsize=(4.6, 3.4), dpi=100, facecolor=CARD)    # the chart sheet, white to match the card
canvas=FigureCanvasTkAgg(figure, master=chart_card)           # put the sheet inside the card
canvas.get_tk_widget().pack(padx=10, pady=(0, 10))
empty_chart()                                                 # show the "click a column" message at the start

window.mainloop()                                             # show the window and keep it open, waiting for clicks
