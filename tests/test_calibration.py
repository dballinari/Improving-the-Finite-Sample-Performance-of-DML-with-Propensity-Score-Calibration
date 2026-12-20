import numpy as np
import pytest

from ps_calibrated_dml.calibration import CALIBRATORS, get_calibrator
from ps_calibrated_dml.constrained_logistic import ConstrainedLogisticRegression


@pytest.fixture
def miscalibrated() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Over-confident scores: the true probability is a shrunk version."""
    rng = np.random.default_rng(0)
    p_true = rng.uniform(0.2, 0.8, size=4000)
    logit = np.log(p_true / (1 - p_true))
    p_hat = 1 / (1 + np.exp(-3 * logit))
    w = rng.binomial(1, p_true).astype(float)
    return p_hat[:2000], w[:2000], p_hat[2000:], p_true[2000:]


@pytest.mark.parametrize("name", sorted(CALIBRATORS))
def test_calibrator_output_is_probability(name, miscalibrated):
    p_cal, w_cal, p_new, _ = miscalibrated
    out = CALIBRATORS[name](p_cal, w_cal, p_new)
    assert out.shape == p_new.shape
    assert np.all((out >= 0) & (out <= 1))


@pytest.mark.parametrize("name", sorted(CALIBRATORS))
def test_calibrator_improves_miscalibrated_scores(name, miscalibrated):
    p_cal, w_cal, p_new, p_true = miscalibrated
    out = CALIBRATORS[name](p_cal, w_cal, p_new)
    mse_raw = np.mean((p_new - p_true) ** 2)
    mse_cal = np.mean((out - p_true) ** 2)
    assert mse_cal < mse_raw


def test_get_calibrator():
    assert get_calibrator("platt_scaling") is CALIBRATORS["platt_scaling"]

    def custom(p_cal, w_cal, p_new):
        return np.asarray(p_new)

    assert get_calibrator(custom) is custom
    with pytest.raises(ValueError, match="Unknown calibrator"):
        get_calibrator("does_not_exist")


def test_constrained_logistic_matches_unconstrained_mle():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5000, 2))
    g = 0.3 + 1.5 * x[:, 0] - 1.0 * x[:, 1]
    y = rng.binomial(1, 1 / (1 + np.exp(-g)))
    clf = ConstrainedLogisticRegression(include_intercept=True).fit(x, y)
    np.testing.assert_allclose(
        [clf.intercept_, *clf.coef_], [0.3, 1.5, -1.0], atol=0.15
    )


def test_constrained_logistic_respects_bounds():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1000, 1))
    y = rng.binomial(1, 1 / (1 + np.exp(2 * x[:, 0])))
    clf = ConstrainedLogisticRegression(include_intercept=True)
    clf.fit(x, y, bounds=[(0.0, None)])
    assert clf.coef_[0] >= 0
    with pytest.raises(ValueError, match="bounds"):
        clf.fit(x, y, bounds=[(0.0, None)] * 3)


def test_constrained_logistic_requires_fit():
    with pytest.raises(RuntimeError, match="not been fitted"):
        ConstrainedLogisticRegression().predict_proba(np.zeros((2, 1)))
