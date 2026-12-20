"""Probability calibration methods for propensity scores.

Every calibrator shares the same signature::

    calibrator(p_cal, w_cal, p_new) -> calibrated probabilities for p_new

where ``p_cal`` are uncalibrated propensity scores on a calibration sample,
``w_cal`` the corresponding binary treatment indicators and ``p_new`` the
uncalibrated propensity scores to be calibrated.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

from ps_calibrated_dml.constrained_logistic import ConstrainedLogisticRegression

__all__ = [
    "CALIBRATORS",
    "Calibrator",
    "beta_scaling",
    "expectation_consistent",
    "get_calibrator",
    "isotonic_regression",
    "platt_scaling",
    "temperature_scaling",
    "venn_abers",
]

Calibrator = Callable[[ArrayLike, ArrayLike, ArrayLike], NDArray[np.float64]]
"""Signature shared by all calibration methods."""

_MIN_TEMPERATURE = 0.1


def _as_1d(a: ArrayLike) -> NDArray[np.float64]:
    """Convert an array-like into a one-dimensional float array."""
    return np.asarray(a, dtype=float).ravel()


def _two_class_log_proba(p: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the log-probabilities of both classes, shape (n_samples, 2)."""
    with np.errstate(divide="ignore"):
        return np.log(np.column_stack((1.0 - p, p)))


def _tempered_proba(
    log_proba: NDArray[np.float64], temperature: float
) -> NDArray[np.float64]:
    """Apply temperature scaling to two-class log-probabilities."""
    p = np.exp(log_proba / temperature)
    return np.asarray(p / np.sum(p, axis=1)[:, np.newaxis], dtype=np.float64)


def expectation_consistent(
    p_cal: ArrayLike, w_cal: ArrayLike, p_new: ArrayLike
) -> NDArray[np.float64]:
    """Calibrate propensity scores with expectation consistent calibration.

    A temperature :math:`T` is chosen so that the average confidence of the
    tempered probabilities matches the classification accuracy on the
    calibration sample.

    Parameters
    ----------
    p_cal : array-like of shape (n_cal,)
        Uncalibrated propensity scores on the calibration sample.
    w_cal : array-like of shape (n_cal,)
        Binary treatment indicators on the calibration sample.
    p_new : array-like of shape (n_new,)
        Uncalibrated propensity scores to calibrate.

    Returns
    -------
    numpy.ndarray of shape (n_new,)
        Calibrated propensity scores.
    """
    p = _as_1d(p_cal)
    w = _as_1d(w_cal)
    log_proba = _two_class_log_proba(p)
    # class prediction as returned by ``predict`` of scikit-learn classifiers
    accuracy = np.mean((p > 0.5).astype(float) == w)

    def loss(temperature: NDArray[np.float64]) -> float:
        tempered = _tempered_proba(log_proba, float(temperature[0]))
        return float((np.mean(np.max(tempered, axis=1)) - accuracy) ** 2)

    temperature = minimize(loss, x0=1.0, bounds=[(_MIN_TEMPERATURE, None)]).x[0]
    return _tempered_proba(_two_class_log_proba(_as_1d(p_new)), temperature)[:, 1]


def temperature_scaling(
    p_cal: ArrayLike, w_cal: ArrayLike, p_new: ArrayLike
) -> NDArray[np.float64]:
    """Calibrate propensity scores with temperature scaling.

    The temperature minimises the negative log-likelihood on the calibration
    sample, as in Guo et al. (2017).

    Parameters
    ----------
    p_cal : array-like of shape (n_cal,)
        Uncalibrated propensity scores on the calibration sample.
    w_cal : array-like of shape (n_cal,)
        Binary treatment indicators on the calibration sample.
    p_new : array-like of shape (n_new,)
        Uncalibrated propensity scores to calibrate.

    Returns
    -------
    numpy.ndarray of shape (n_new,)
        Calibrated propensity scores.

    References
    ----------
    .. [1] Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). "On
       Calibration of Modern Neural Networks". *Proceedings of the 34th
       International Conference on Machine Learning*, PMLR 70, 1321-1330.
    """
    log_proba = _two_class_log_proba(_as_1d(p_cal))
    w = _as_1d(w_cal)

    def loss(temperature: NDArray[np.float64]) -> float:
        p = _tempered_proba(log_proba, float(temperature[0]))[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(-np.sum(w * np.log(p) + (1 - w) * np.log(1 - p)))

    temperature = minimize(
        loss, x0=1.0, method="L-BFGS-B", bounds=[(_MIN_TEMPERATURE, None)]
    ).x[0]
    return _tempered_proba(_two_class_log_proba(_as_1d(p_new)), temperature)[:, 1]


def isotonic_regression(
    p_cal: ArrayLike, w_cal: ArrayLike, p_new: ArrayLike
) -> NDArray[np.float64]:
    """Calibrate propensity scores with isotonic regression.

    Calibrated scores are clipped to ``[0.001, 0.999]``.

    Parameters
    ----------
    p_cal : array-like of shape (n_cal,)
        Uncalibrated propensity scores on the calibration sample.
    w_cal : array-like of shape (n_cal,)
        Binary treatment indicators on the calibration sample.
    p_new : array-like of shape (n_new,)
        Uncalibrated propensity scores to calibrate.

    Returns
    -------
    numpy.ndarray of shape (n_new,)
        Calibrated propensity scores.
    """
    iso_reg = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
    iso_reg.fit(_as_1d(p_cal), _as_1d(w_cal))
    return np.asarray(iso_reg.transform(_as_1d(p_new)), dtype=np.float64)


def platt_scaling(
    p_cal: ArrayLike, w_cal: ArrayLike, p_new: ArrayLike
) -> NDArray[np.float64]:
    """Calibrate propensity scores with Platt scaling.

    A logistic regression of the treatment on the uncalibrated score is fit,
    with the slope constrained to be non-negative.

    Parameters
    ----------
    p_cal : array-like of shape (n_cal,)
        Uncalibrated propensity scores on the calibration sample.
    w_cal : array-like of shape (n_cal,)
        Binary treatment indicators on the calibration sample.
    p_new : array-like of shape (n_new,)
        Uncalibrated propensity scores to calibrate.

    Returns
    -------
    numpy.ndarray of shape (n_new,)
        Calibrated propensity scores.

    References
    ----------
    .. [1] Platt, J. (1999). "Probabilistic outputs for support vector
       machines and comparisons to regularized likelihood methods".
       *Advances in Large Margin Classifiers*, 10(3), 61-74.
    """
    clf = ConstrainedLogisticRegression(include_intercept=True)
    clf.fit(_as_1d(p_cal)[:, np.newaxis], _as_1d(w_cal), bounds=[(0.0, None)])
    return clf.predict_proba(_as_1d(p_new)[:, np.newaxis])


def _beta_features(p: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the features ``(log p, -log(1 - p))`` used by beta calibration."""
    with np.errstate(divide="ignore"):
        return np.column_stack((np.log(p), -np.log(1.0 - p)))


def beta_scaling(
    p_cal: ArrayLike, w_cal: ArrayLike, p_new: ArrayLike
) -> NDArray[np.float64]:
    """Calibrate propensity scores with beta calibration.

    A logistic regression of the treatment on ``log p`` and ``-log(1 - p)`` is
    fit, with both slopes constrained to be non-negative.

    Parameters
    ----------
    p_cal : array-like of shape (n_cal,)
        Uncalibrated propensity scores on the calibration sample.
    w_cal : array-like of shape (n_cal,)
        Binary treatment indicators on the calibration sample.
    p_new : array-like of shape (n_new,)
        Uncalibrated propensity scores to calibrate.

    Returns
    -------
    numpy.ndarray of shape (n_new,)
        Calibrated propensity scores.

    References
    ----------
    .. [1] Kull, M., Silva Filho, T. M. and Flach, P. (2017). "Beyond
       sigmoids: How to obtain well-calibrated probabilities from binary
       classifiers with beta calibration". *Electronic Journal of
       Statistics*, 11(2), 5052-5080.
    """
    clf = ConstrainedLogisticRegression(include_intercept=True)
    clf.fit(
        _beta_features(_as_1d(p_cal)),
        _as_1d(w_cal),
        bounds=[(0.0, None), (0.0, None)],
    )
    return clf.predict_proba(_beta_features(_as_1d(p_new)))


def venn_abers(
    p_cal: ArrayLike, w_cal: ArrayLike, p_new: ArrayLike
) -> NDArray[np.float64]:
    """Calibrate propensity scores with inductive Venn-ABERS predictors.

    Parameters
    ----------
    p_cal : array-like of shape (n_cal,)
        Uncalibrated propensity scores on the calibration sample.
    w_cal : array-like of shape (n_cal,)
        Binary treatment indicators on the calibration sample.
    p_new : array-like of shape (n_new,)
        Uncalibrated propensity scores to calibrate.

    Returns
    -------
    numpy.ndarray of shape (n_new,)
        Calibrated propensity scores.

    References
    ----------
    .. [1] Vovk, V., Petej, I. and Fedorova, V. (2015). "Large-scale
       probabilistic predictors with and without guarantees of validity".
       *Advances in Neural Information Processing Systems*, 28.
    """
    from venn_abers import VennAbers

    p = _as_1d(p_cal)
    p_test = _as_1d(p_new)
    va = VennAbers()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"All-NaN (slice|axis) encountered")
        va.fit(np.column_stack((1.0 - p, p)), _as_1d(w_cal))
    p_prime, _ = va.predict_proba(np.column_stack((1.0 - p_test, p_test)))
    return np.asarray(p_prime[:, 1], dtype=np.float64)


CALIBRATORS: dict[str, Calibrator] = {
    "expectation_consistent": expectation_consistent,
    "temperature_scaling": temperature_scaling,
    "isotonic_regression": isotonic_regression,
    "platt_scaling": platt_scaling,
    "beta_scaling": beta_scaling,
    "venn_abers": venn_abers,
}
"""Registry of the available calibration methods, keyed by name."""


def get_calibrator(calibrator: str | Calibrator) -> Calibrator:
    """Resolve a calibration method from its name.

    Parameters
    ----------
    calibrator : str or callable
        Name of a method in :data:`CALIBRATORS` or a callable with the
        signature ``calibrator(p_cal, w_cal, p_new)``.

    Returns
    -------
    callable
        The calibration function.

    Raises
    ------
    ValueError
        If ``calibrator`` is a string that does not name a known method.
    """
    if callable(calibrator):
        return calibrator
    try:
        return CALIBRATORS[calibrator]
    except KeyError:
        msg = (
            f"Unknown calibrator {calibrator!r}. "
            f"Choose one of {sorted(CALIBRATORS)} or pass a callable."
        )
        raise ValueError(msg) from None
