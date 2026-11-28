# Changelog

## 0.2.0 (2026-11-28)

- Rewritten engine (`driftcheck/engine.py`): one `check_drift(old_file, new_file)` function running KS or chi-square, PSI, a domain classifier and an MMD permutation test
- Redesigned window: step-by-step panel, verdict line, three result tiles, sorted table and old-vs-new charts
- Clear error message when a file can't be read
- Report export (JSON) and reproducible script export kept

## 0.1.0 (2026-11-26)

- First version: KS, chi-square, PSI, MMD and domain classifier tests
- Tkinter GUI with per-feature plots and background processing
- JSON report and Python script export, global seed, saved settings
