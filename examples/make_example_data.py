"""Create a small synthetic example: income and age drift, region does not.

Run:  python examples/make_example_data.py
Writes examples/reference.csv and examples/current.csv (released under the MIT License).
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
here = Path(__file__).parent


def make(n: int, income_mean: float, age_mean: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "income": rng.normal(income_mean, 800, n).round(),
            "age": rng.normal(age_mean, 10, n).round().clip(18, 90),
            "years_customer": rng.poisson(4, n),
            "region": rng.choice(["Beirut", "North", "South", "Bekaa"], n, p=[0.4, 0.2, 0.2, 0.2]),
        }
    )


make(1000, 2000, 40).to_csv(here / "reference.csv", index=False)
make(800, 2400, 34).to_csv(here / "current.csv", index=False)
print("Wrote reference.csv and current.csv")
