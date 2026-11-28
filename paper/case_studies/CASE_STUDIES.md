# driftcheck case studies

Run with `python run_cases.py` after installing driftcheck 0.2.0 (`pip install -e .` from the repository root). Every random step uses seed 42. Each case writes a results table, a JSON report, a reproduce script and two figures into `results/`.

## Case 1: red wine model used on white wine

Reference: 1,599 red wines. New data: 4,898 white wines. 11 chemical measurements each.

All 11 features drifted. The domain classifier separated red from white almost perfectly (AUC 0.997) and the MMD test gave p = 0.005, the smallest value 200 permutations can produce. The largest shifts were total sulfur dioxide (PSI 4.81) and chlorides (PSI 4.34). Alcohol barely moved (PSI 0.16, under the 0.2 threshold), but the KS test still flagged it because the samples are large.

Does it matter? A random forest trained to spot good wines (quality 6 or higher) scored 79.4% accuracy on held-out red wines and 66.0% on white wines. 66.5% of white wines are rated good, so on white wine the model does no better than answering "good" every time.

Figures: `wine_psi.png`, `wine_distributions.png`

## Case 2: cars from 1970-76 compared with 1977-82

Reference: 214 cars from model years 1970-76. New data: 178 cars from 1977-82. Features: cylinders, displacement, horsepower, weight, acceleration, origin. Fuel economy (mpg) is the target and is not part of the drift check.

All 6 features drifted (domain classifier AUC 0.763, MMD p = 0.005). Weight shifted most (PSI 0.95), then horsepower (0.80) and displacement (0.54). Later cars are lighter and less powerful, and the share of Japanese cars doubled from 13% to 28%. Origin was flagged by the chi-square test even though its PSI (0.13) stayed under the threshold, so the two measures disagree on that feature.

Does it matter? A random forest predicting mpg had a mean absolute error of 1.65 mpg on held-out 1970-76 cars and 5.17 mpg on 1977-82 cars, about three times worse.

Figures: `mpg_psi.png`, `mpg_distributions.png`

## Control: two random halves of the white wine data

Both halves come from the same data, so no drift should be found. None of the 11 features was flagged, the domain classifier AUC was 0.353 (no better than chance) and MMD p = 0.76. This shows the tool does not raise false alarms on stable data.

## Summary table

| Case | Rows (ref / new) | Features drifted | Classifier AUC | MMD p | Model on ref holdout | Model on new data |
|---|---|---|---|---|---|---|
| Red vs white wine | 1,599 / 4,898 | 11 of 11 | 0.997 | 0.005 | 79.4% accuracy | 66.0% accuracy |
| Cars 1970-76 vs 1977-82 | 214 / 178 | 6 of 6 | 0.763 | 0.005 | MAE 1.65 mpg | MAE 5.17 mpg |
| Control (random halves) | 2,449 / 2,449 | 0 of 11 | 0.353 | 0.761 | n/a | n/a |

## Data sources

Both datasets are from the UCI Machine Learning Repository under the CC BY 4.0 license, which allows redistribution with credit.

- Cortez, P., Cerdeira, A., Almeida, F., Matos, T., Reis, J. (2009). Wine Quality. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T
- Quinlan, R. (1993). Auto MPG. UCI Machine Learning Repository. https://doi.org/10.24432/C5859H

The copies in `data/` were taken from public GitHub mirrors of these files. Before submitting, download the originals from the UCI pages above and rerun `run_cases.py` to confirm the numbers match. The Auto MPG copy has 6 rows with missing horsepower, which are dropped.
