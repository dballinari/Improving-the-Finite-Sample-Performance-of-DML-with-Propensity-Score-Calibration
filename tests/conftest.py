import numpy as np
import pytest


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Simulated data with confounding and a true ATE of 1."""
    rng = np.random.default_rng(42)
    n, p = 2000, 4
    x = rng.normal(size=(n, p))
    e = 1 / (1 + np.exp(-(0.8 * x[:, 0] - 0.5 * x[:, 1])))
    w = rng.binomial(1, e).astype(float)
    y = x[:, 0] + 0.5 * x[:, 1] ** 2 + w + rng.normal(size=n)
    return y, w, x, 1.0
