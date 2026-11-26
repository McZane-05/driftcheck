"""Tkinter interface. It only calls driftcheck.core and driftcheck.io."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from driftcheck.core.analysis import DriftReport, run_analysis  # noqa: E402
from driftcheck.core.detectors import is_numeric  # noqa: E402
from driftcheck.core.settings import Settings  # noqa: E402
from driftcheck.io.files import export_json, export_script, load_table  # noqa: E402

SETTINGS_FILE = Path.home() / ".driftcheck_settings.json"


class DriftApp(tk.Tk):
    """Main window: load two files, run the analysis, inspect and export results."""

    def __init__(self) -> None:
        super().__init__()
        self.title("driftcheck")
        self.geometry("1000x650")
        self.settings = Settings.load(SETTINGS_FILE) if SETTINGS_FILE.exists() else Settings()
        self.ref_path: str = ""
        self.cur_path: str = ""
        self.reference = None
        self.current = None
        self.report: DriftReport | None = None
        self.messages: queue.Queue = queue.Queue()
        self._build()

    # ---------- layout ----------
    def _build(self) -> None:
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Load reference data", command=self._load_ref).pack(side="left")
        self.ref_label = ttk.Label(top, text="none", width=25)
        self.ref_label.pack(side="left", padx=6)
        ttk.Button(top, text="Load new data", command=self._load_cur).pack(side="left")
        self.cur_label = ttk.Label(top, text="none", width=25)
        self.cur_label.pack(side="left", padx=6)

        ttk.Label(top, text="Seed").pack(side="left")
        self.seed_var = tk.IntVar(value=self.settings.seed)
        ttk.Entry(top, textvariable=self.seed_var, width=6).pack(side="left", padx=4)
        self.run_btn = ttk.Button(top, text="Run analysis", command=self._run)
        self.run_btn.pack(side="left", padx=6)

        bar = ttk.Frame(self, padding=(8, 0))
        bar.pack(fill="x")
        self.progress = ttk.Progressbar(bar, maximum=1.0)
        self.progress.pack(side="left", fill="x", expand=True)
        self.status = ttk.Label(bar, text="Load two datasets to start", width=40)
        self.status.pack(side="left", padx=6)

        self.summary = ttk.Label(self, text="", padding=8, font=("TkDefaultFont", 10, "bold"))
        self.summary.pack(fill="x")

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=4)

        cols = ("feature", "test", "p_value", "psi", "importance", "drift")
        self.table = ttk.Treeview(body, columns=cols, show="headings", height=20)
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(c, width=90, anchor="center")
        self.table.bind("<<TreeviewSelect>>", self._on_select)
        body.add(self.table, weight=1)

        self.figure = Figure(figsize=(5, 4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=body)
        body.add(self.canvas.get_tk_widget(), weight=1)

        bottom = ttk.Frame(self, padding=8)
        bottom.pack(fill="x")
        ttk.Button(bottom, text="Export JSON report", command=self._export_json).pack(side="left")
        ttk.Button(bottom, text="Export Python script", command=self._export_script).pack(side="left", padx=6)

    # ---------- loading ----------
    def _pick(self) -> str:
        return filedialog.askopenfilename(filetypes=[("Data", "*.csv *.xlsx *.xls"), ("All", "*.*")])

    def _load_ref(self) -> None:
        path = self._pick()
        if path:
            try:
                self.reference = load_table(path)
            except Exception as exc:  # shown to the user, not swallowed
                messagebox.showerror("Could not load file", str(exc))
                return
            self.ref_path = path
            self.ref_label.config(text=f"{Path(path).name} ({len(self.reference)} rows)")

    def _load_cur(self) -> None:
        path = self._pick()
        if path:
            try:
                self.current = load_table(path)
            except Exception as exc:
                messagebox.showerror("Could not load file", str(exc))
                return
            self.cur_path = path
            self.cur_label.config(text=f"{Path(path).name} ({len(self.current)} rows)")

    # ---------- running in a worker thread ----------
    def _run(self) -> None:
        if self.reference is None or self.current is None:
            messagebox.showwarning("Missing data", "Load both the reference and the new dataset first.")
            return
        try:
            self.settings.seed = int(self.seed_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Invalid seed", "The seed must be a whole number.")
            return
        self.settings.save(SETTINGS_FILE)
        self.run_btn.state(["disabled"])
        threading.Thread(target=self._worker, daemon=True).start()
        self.after(100, self._poll)

    def _worker(self) -> None:
        try:
            report = run_analysis(
                self.reference,
                self.current,
                self.settings,
                progress=lambda f, m: self.messages.put(("progress", f, m)),
            )
            self.messages.put(("done", report, None))
        except Exception as exc:
            self.messages.put(("error", exc, None))

    def _poll(self) -> None:
        try:
            while True:
                kind, a, b = self.messages.get_nowait()
                if kind == "progress":
                    self.progress["value"] = a
                    self.status.config(text=b)
                elif kind == "done":
                    self._show(a)
                    self.run_btn.state(["!disabled"])
                    return
                elif kind == "error":
                    self.run_btn.state(["!disabled"])
                    self.status.config(text="Failed")
                    messagebox.showerror("Analysis failed", str(a))
                    return
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ---------- results ----------
    def _show(self, report: DriftReport) -> None:
        self.report = report
        self.table.delete(*self.table.get_children())
        for _, r in report.to_frame().iterrows():
            self.table.insert(
                "",
                "end",
                values=(r["name"], r["test_name"], f"{r['p_value']:.4f}", f"{r['psi']:.3f}",
                        f"{r['importance']:.3f}", "YES" if r["drift"] else "no"),
            )
        self.summary.config(
            text=(
                f"{len(report.drifted_features)} of {len(report.features)} features drifted   |   "
                f"MMD p = {report.mmd_p_value:.4f} ({'drift' if report.mmd_drift else 'no drift'})   |   "
                f"Domain classifier AUC = {report.classifier_auc:.3f} "
                f"({'drift' if report.classifier_drift else 'no drift'})"
            )
        )

    def _on_select(self, _event=None) -> None:
        sel = self.table.selection()
        if not sel or self.reference is None:
            return
        name = self.table.item(sel[0], "values")[0]
        ref, cur = self.reference[name].dropna(), self.current[name].dropna()
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        if is_numeric(ref):
            ax.hist(ref, bins=30, alpha=0.5, density=True, label="reference")
            ax.hist(cur, bins=30, alpha=0.5, density=True, label="new")
        else:
            a = ref.astype(str).value_counts(normalize=True)
            b = cur.astype(str).value_counts(normalize=True)
            both = a.to_frame("reference").join(b.to_frame("new"), how="outer").fillna(0)
            both.plot.bar(ax=ax)
        ax.set_title(name)
        ax.legend()
        self.figure.tight_layout()
        self.canvas.draw()

    # ---------- export ----------
    def _export_json(self) -> None:
        if self.report is None:
            messagebox.showinfo("Nothing to export", "Run an analysis first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".json")
        if path:
            export_json(self.report, path, self.ref_path, self.cur_path)

    def _export_script(self) -> None:
        if self.report is None:
            messagebox.showinfo("Nothing to export", "Run an analysis first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".py")
        if path:
            export_script(self.report, path, self.ref_path, self.cur_path)


def launch() -> None:
    """Open the main window."""
    DriftApp().mainloop()
