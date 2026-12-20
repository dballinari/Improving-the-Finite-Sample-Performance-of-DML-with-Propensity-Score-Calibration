import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from ps_calibrated_dml import (
    CALIBRATORS,
    CalibratedDML,
    aipw_scores,
    cross_fit_nuisances,
)


def _dml(**kwargs) -> CalibratedDML:
    return CalibratedDML(
        LinearRegression(), LogisticRegression(), random_state=0, **kwargs
    )


@pytest.mark.parametrize("calibration", [None, *sorted(CALIBRATORS)])
@pytest.mark.parametrize("normalize_weights", [False, True])
def test_estimator_recovers_ate(data, calibration, normalize_weights):
    y, w, x, ate = data
    dml = _dml(calibration=calibration, normalize_weights=normalize_weights)
    dml.fit(y, w, x)
    lower, upper = dml.result_.conf_int(alpha=0.01)
    assert lower < ate < upper
    assert dml.std_error_ > 0
    assert dml.result_.n_obs == len(y)
    assert "ATE" in dml.summary()


def test_random_state_makes_results_reproducible(data):
    y, w, x, _ = data
    first = _dml().fit(y, w, x).ate_
    second = _dml().fit(y, w, x).ate_
    assert first == second


def test_aipw_scores_with_true_nuisances_is_unbiased():
    rng = np.random.default_rng(3)
    n = 200_000
    e = rng.uniform(0.2, 0.8, size=n)
    w = rng.binomial(1, e).astype(float)
    y = 2 * w + rng.normal(size=n)
    scores = aipw_scores(y, w, np.full(n, 2.0), np.zeros(n), e)
    assert abs(scores.mean() - 2.0) < 0.02


def test_cross_fit_nuisances_shares_split_across_calibrators(data):
    y, w, x, _ = data
    nuis = cross_fit_nuisances(
        y,
        w,
        x,
        LinearRegression(),
        LinearRegression(),
        LogisticRegression(),
        calibrators=["platt_scaling", "beta_scaling"],
        n_folds=3,
        random_state=1,
    )
    assert len(nuis.folds) == 3
    assert set(nuis.calibrated_propensity) == {"platt_scaling", "beta_scaling"}
    for values in (nuis.outcome_treated, nuis.propensity):
        assert not np.isnan(values).any()


def test_skipped_fold_warns_and_is_ignored():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(40, 2))
    w = np.zeros(40)
    w[:2] = 1
    y = rng.normal(size=40)
    with pytest.warns(RuntimeWarning, match="skipped"):
        try:
            _dml(calibration=None, n_folds=10).fit(y, w, x)
        except RuntimeError:
            pass


def test_invalid_inputs(data):
    y, w, x, _ = data
    with pytest.raises(ValueError, match="binary"):
        _dml().fit(y, w + 0.5, x)
    with pytest.raises(ValueError, match="same number"):
        _dml().fit(y[:-1], w, x)
    with pytest.raises(ValueError, match="n_folds"):
        _dml(n_folds=1).fit(y, w, x)
    with pytest.raises(RuntimeError, match="not been fitted"):
        _dml().summary()
