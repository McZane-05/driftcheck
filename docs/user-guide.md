# Driftcheck user guide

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
- **Classifier AUC**: how easily a model can tell old rows from new ones, measured on rows it did not train on. About 0.5 means it can't. The line under it gives the corrected p-value; the number turns red when it is below 0.05.
- **MMD p-value**: compares whole rows, after correction. Below 0.05 means the data changed as a whole.

All p-values in the window are corrected together (Holm), because checking many columns at once would otherwise raise false alarms. On data that has not changed, a false "Drift detected" happens about 5% of the time.

The table has one row per column, the biggest change first. Changed columns are shown in red with a ⚠ sign, also when the row is selected.

- **Test**: KS for number columns, chi-square for text columns and for number columns with 10 or fewer different values.
- **p (adj.)**: the corrected p-value. Below 0.05 means the column changed.
- **Change (PSI)**: the size of the change in words. Small is below 0.1, moderate is 0.1 to 0.2, large is above 0.2. With big files a column can be flagged even when the change is small: the change is real but may not matter. With small files PSI can be large by luck alone, so Driftcheck also mixes the two files, splits them again at random 200 times, and shows **by chance** when the real PSI is no bigger than what those random splits reach.
- **Direction**: whether the new values are higher or lower on average (number columns only).
- **Drift**: ⚠ Yes if the corrected p-value is below 0.05.

Click a row to see that column's old values (blue) and new values (orange) in the chart. The dashed lines mark the old and new averages.

## Limits

Driftcheck compares the input data only (covariate shift). It cannot see a change in how the inputs relate to the outcome (concept shift) unless the outcome column is in both files.

## Saving

- **Save report (JSON)**: every result, the file names and the random seed.
- **Save as Python script**: a script that reruns the same check without the window.

## Common problems

- *"Could not read the files"*: check that both files are CSV files and open correctly in Excel.
- *A column is missing from the results*: its name must be spelled exactly the same in both files, including capitals.
