# Changelog

## 0.3.1 (2026-12-11)

- Each column now has a chance level for PSI (`psi_chance`): the 95th percentile of PSI over 200 random re-splits of the two files. The window shows "by chance" when the real PSI is no bigger, so a large-looking PSI from small files is not mistaken for a real change

## 0.3.0 (2026-12-12)

- One multiple-testing correction across every test (all columns plus the two whole-row tests): Holm by default, Benjamini-Hochberg or none as options (`check_drift(..., correction="holm")`)
- Domain classifier now trains on one half and scores the other half, and reports a p-value (one-sided Mann-Whitney test on the held-out scores) instead of using a fixed AUC of 0.6
- MMD uses 1,000 permutations (smallest possible p about 0.001); Gaussian kernel with the median-distance bandwidth
- Number columns with 10 or fewer distinct values use the chi-square test instead of KS
- PSI is shown as an effect size in words (small, moderate, large) and no longer flags columns on its own
- Window: drifted rows stay red when selected and carry a warning sign, a Direction column, dashed lines at the old and new averages on the chart, progress bar empty until a check starts
- `check_drift` accepts pandas tables as well as file names
- 20 tests, including checks against scipy and a simulated false-alarm test
- Validation experiments in `paper/validation/`

## 0.2.0 (2026-11-28)

- Rewritten engine (`driftcheck/engine.py`): one `check_drift(old_file, new_file)` function running KS or chi-square, PSI, a domain classifier and an MMD permutation test
- Redesigned window: step-by-step panel, verdict line, three result tiles, sorted table and old-vs-new charts
- Clear error message when a file can't be read
- Report export (JSON) and reproducible script export kept

## 0.1.0 (2026-11-26)

- First version: KS, chi-square, PSI, MMD and domain classifier tests
- Tkinter GUI with per-feature plots and background processing
- JSON report and Python script export, global seed, saved settings
