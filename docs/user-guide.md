# driftcheck user guide

## What you need

Two tables with the same columns, saved as CSV or Excel:

- **Reference data**: the data your model was trained on.
- **New data**: the data you want to check.

Columns that appear in only one file are ignored.

## Running an analysis

1. Click **Load reference data** and choose the first file.
2. Click **Load new data** and choose the second file.
3. Change the seed if you want. The same seed always gives the same results.
4. Click **Run analysis**. The progress bar shows each step, and the window stays usable while it runs.

## Reading the results

The line above the table gives the overall answer:

- **Features drifted**: how many columns changed.
- **MMD p-value**: below 0.05 means the data as a whole has changed.
- **Domain classifier AUC**: how easily a model can tell old rows from new ones. Around 0.5 means no drift. Above 0.6 counts as drift.

The table has one row per column, sorted by PSI with the largest shift first:

- **test / p_value**: KS test for numbers, chi-square for categories, after Bonferroni correction.
- **psi**: below 0.1 is stable, 0.1–0.2 is a moderate shift, above 0.2 is a large shift.
- **importance**: how much the domain classifier relied on this column. High values point to the columns driving the drift.
- **drift**: YES if either the test or PSI flags the column.

Click a row to compare the old and new distributions of that column.

## Exporting

- **Export JSON report**: all results, settings, file names and package versions.
- **Export Python script**: a script that reruns the same analysis without the GUI.

## Common problems

- *"The two datasets have no columns in common"*: check that the column names match exactly, including capitals.
- *Slow on large files*: MMD uses at most 1000 rows from each file. The domain classifier uses all rows, so very large files take longer.
