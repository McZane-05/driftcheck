# driftcheck user guide

## What you need

Two CSV files with the same columns:

- **Old data**: the data your model was trained on.
- **New data**: the data you want to check.

Columns that appear in only one file are ignored.

## Running a check

1. Under **Step 1**, click **Choose file...** and pick the old data.
2. Under **Step 2**, click **Choose file...** and pick the new data.
3. Click **Check for drift**. The progress bar moves while it works, and the window stays usable. It takes a few seconds.

## Reading the results

The line at the top gives the answer: **Drift detected** in red or **No drift detected** in green, with the column that gave the new data away most.

The three tiles underneath:

- **Columns changed**: how many columns were flagged.
- **Classifier AUC**: how easily a model can tell old rows from new ones. About 0.5 means it can't, so nothing changed. Above 0.6 counts as drift.
- **MMD p-value**: compares whole rows. Below 0.05 means the data changed as a whole.

The table has one row per column, the biggest change first. Changed columns are shown in red.

- **Test**: KS for number columns, chi-square for text columns.
- **p-value**: below 0.05 means the column changed.
- **PSI**: the size of the change. Below 0.1 is stable, 0.1 to 0.2 is a moderate shift, above 0.2 is a large shift.
- **Drift**: Yes if either the p-value or the PSI flags the column.

Click a row to see that column's old values (blue) and new values (orange) in the chart.

## Saving

- **Save report (JSON)**: every result, the file names and the random seed.
- **Save as Python script**: a script that reruns the same check without the window.

## Common problems

- *"Could not read the files"*: check that both files are CSV files and open correctly in Excel.
- *A column is missing from the results*: its name must be spelled exactly the same in both files, including capitals.
