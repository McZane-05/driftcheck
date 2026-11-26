import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def same():
    """Two samples from the same distribution."""
    rng = np.random.default_rng(0)
    make = lambda n: pd.DataFrame(
        {"x": rng.normal(0, 1, n), "y": rng.normal(5, 2, n), "c": rng.choice(["a", "b", "c"], n)}
    )
    return make(400), make(400)


@pytest.fixture
def shifted():
    """Column x is shifted in the new data; y and c are not."""
    rng = np.random.default_rng(1)
    ref = pd.DataFrame(
        {"x": rng.normal(0, 1, 400), "y": rng.normal(5, 2, 400), "c": rng.choice(["a", "b", "c"], 400)}
    )
    cur = pd.DataFrame(
        {"x": rng.normal(1.5, 1, 400), "y": rng.normal(5, 2, 400), "c": rng.choice(["a", "b", "c"], 400)}
    )
    return ref, cur
