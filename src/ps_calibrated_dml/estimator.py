"""Double/debiased machine learning with calibrated propensity scores."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm
from sklearn.base import clone
from sklearn.utils import check_random_state

from ps_calibrated_dml.calibration import Calibrator, get_calibrator

__all__ = [
    "ATEResult",
    "CalibratedDML",
    "Classifier",
    "NuisancePredictions",
    "Regressor",
    "aipw_scores",
    "cross_fit_nuisances",
]

FloatArray = NDArray[np.float64]
RandomState = int | np.random.RandomState | None


class Regressor(Protocol):
    """Interface of a scikit-learn style regressor."""

    def fit(self, x: FloatArray, y: FloatArray) -> object:
        """Fit the model."""

    def predict(self, x: FloatArray) -> ArrayLike:
        """Predict the outcome."""


class Classifier(Protocol):
    """Interface of a scikit-learn style probabilistic classifier."""

    def fit(self, x: FloatArray, y: FloatArray) -> object:
        """Fit the model."""

    def predict_proba(self, x: FloatArray) -> FloatArray:
        """Predict class probabilities."""


@dataclass(frozen=True)
class NuisancePredictions:
    r"""Out-of-fold predictions of the nuisance functions.

    Observations in a fold that was skipped (because a treatment group was
    empty in its training or test part) are ``NaN``.

    Attributes
    ----------
    outcome_treated : numpy.ndarray of shape (n_samples,)
        Predicted outcome under treatment, :math:`\hat\mu_1(x)`.
    outcome_not_treated : numpy.ndarray of shape (n_samples,)
        Predicted outcome without treatment, :math:`\hat\mu_0(x)`.
    propensity : numpy.ndarray of shape (n_samples,)
        Uncalibrated propensity score, :math:`\hat e(x)`.
    calibrated_propensity : dict of str to numpy.ndarray
        Calibrated propensity scores, one entry per calibration method.
    folds : list of numpy.ndarray
        Indices of the observations in each cross-fitting fold.
    """

    outcome_treated: FloatArray
    outcome_not_treated: FloatArray
    propensity: FloatArray
    calibrated_propensity: dict[str, FloatArray] = field(default_factory=dict)
    folds: list[NDArray[np.intp]] = field(default_factory=list)


@dataclass(frozen=True)
class ATEResult:
    """Estimate of the average treatment effect and its uncertainty.

    Attributes
    ----------
    estimate : float
        Point estimate of the average treatment effect.
    std_error : float
        Standard error of the estimate.
    n_obs : int
        Number of observations with a valid score.
    """

    estimate: float
    std_error: float
    n_obs: int

    @property
    def t_stat(self) -> float:
        """float: t-statistic for the null hypothesis of no effect."""
        return self.estimate / self.std_error

    @property
    def p_value(self) -> float:
        """float: Two-sided p-value for the null hypothesis of no effect."""
        return float(2.0 * norm.sf(abs(self.t_stat)))

    def conf_int(self, alpha: float = 0.05) -> tuple[float, float]:
        """Compute a normal-approximation confidence interval.

        Parameters
        ----------
        alpha : float, default=0.05
            Significance level; the interval has coverage ``1 - alpha``.

        Returns
        -------
        tuple of float
            Lower and upper bound of the confidence interval.
        """
        z = float(norm.ppf(1.0 - alpha / 2.0))
        return (self.estimate - z * self.std_error, self.estimate + z * self.std_error)

    def summary(self, alpha: float = 0.05) -> str:
        """Format the result as a short text table.

        Parameters
        ----------
        alpha : float, default=0.05
            Significance level of the reported confidence interval.

        Returns
        -------
        str
            Human-readable summary.
        """
        lower, upper = self.conf_int(alpha)
        level = f"{100 * (1 - alpha):g}%"
        return (
            f"{'ATE':>10} {'Std. err.':>10} {'t':>8} {'p-value':>8} "
            f"{level + ' CI':>22}\n"
            f"{self.estimate:>10.4f} {self.std_error:>10.4f} {self.t_stat:>8.3f} "
            f"{self.p_value:>8.4f} [{lower:>9.4f}, {upper:>9.4f}]"
        )


def _check_inputs(
    y: ArrayLike, w: ArrayLike, x: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate and convert the data to numpy arrays."""
    y_arr = np.asarray(y, dtype=float).ravel()
    w_arr = np.asarray(w, dtype=float).ravel()
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, np.newaxis]
    n = x_arr.shape[0]
    if y_arr.shape[0] != n or w_arr.shape[0] != n:
        msg = (
            "y, w and x must have the same number of observations; got "
            f"{y_arr.shape[0]}, {w_arr.shape[0]} and {n}."
        )
        raise ValueError(msg)
    if not np.all(np.isin(w_arr, (0.0, 1.0))):
        msg = "The treatment w must be binary, taking values 0 and 1."
        raise ValueError(msg)
    return y_arr, w_arr, x_arr


def _random_split(
    n: int, n_splits: int, rng: np.random.RandomState
) -> list[NDArray[np.intp]]:
    """Randomly split ``range(n)`` into ``n_splits`` parts of similar size."""
    idx = rng.choice(np.arange(n), size=n, replace=False)
    return list(np.array_split(idx, n_splits))


def _complement(parts: Sequence[NDArray[np.intp]], k: int) -> NDArray[np.intp]:
    """Concatenate all parts except the ``k``-th one."""
    return np.concatenate([p for j, p in enumerate(parts) if j != k])


def _calibrate_fold(
    p: FloatArray,
    w: FloatArray,
    calibrators: dict[str, Calibrator],
    n_splits: int,
    rng: np.random.RandomState,
) -> dict[str, FloatArray]:
    """Cross-calibrate propensity scores within one cross-fitting test fold.

    The fold is split at random into ``n_splits`` parts; the scores of each
    part are calibrated with a calibrator fitted on the remaining parts. All
    calibration methods share the same split.
    """
    out = {name: np.full(p.shape[0], np.nan) for name in calibrators}
    parts = _random_split(p.shape[0], n_splits, rng)
    for k, part in enumerate(parts):
        rest = _complement(parts, k)
        for name, calibrator in calibrators.items():
            out[name][part] = calibrator(p[rest], w[rest], p[part])
    return out


def cross_fit_nuisances(
    y: ArrayLike,
    w: ArrayLike,
    x: ArrayLike,
    model_outcome_treated: Regressor,
    model_outcome_not_treated: Regressor,
    model_propensity: Classifier,
    calibrators: Sequence[str | Calibrator] | dict[str, str | Calibrator] = (),
    n_folds: int = 2,
    n_calibration_folds: int = 2,
    random_state: RandomState = None,
) -> NuisancePredictions:
    """Estimate the nuisance functions by cross-fitting.

    The sample is split into ``n_folds`` folds. For each fold, the outcome
    models are fit on the treated and non-treated observations of the other
    folds and the propensity model on all observations of the other folds.
    The fitted models then predict on the held-out fold. The propensity
    scores of the held-out fold are additionally calibrated by splitting the
    fold into ``n_calibration_folds`` parts and calibrating each part with a
    calibrator fitted on the other parts.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Outcome.
    w : array-like of shape (n_samples,)
        Binary treatment indicator.
    x : array-like of shape (n_samples, n_features)
        Covariates.
    model_outcome_treated : scikit-learn regressor
        Unfitted model for the outcome of the treated; it is cloned.
    model_outcome_not_treated : scikit-learn regressor
        Unfitted model for the outcome of the non-treated; it is cloned.
    model_propensity : scikit-learn classifier
        Unfitted classifier with a ``predict_proba`` method; it is cloned.
    calibrators : sequence or dict, default=()
        Calibration methods to apply, given by name (see
        :data:`ps_calibrated_dml.calibration.CALIBRATORS`) or as callables. A
        dict maps the keys used in the output to the methods.
    n_folds : int, default=2
        Number of cross-fitting folds.
    n_calibration_folds : int, default=2
        Number of folds used to cross-calibrate within each held-out fold.
    random_state : int, numpy.random.RandomState or None, default=None
        Controls the random sample splits. ``None`` uses numpy's global
        random state.

    Returns
    -------
    NuisancePredictions
        Out-of-fold nuisance predictions.
    """
    y_arr, w_arr, x_arr = _check_inputs(y, w, x)
    rng = check_random_state(random_state)

    if isinstance(calibrators, dict):
        calibrator_map = {k: get_calibrator(v) for k, v in calibrators.items()}
    else:
        calibrator_map = {
            (c if isinstance(c, str) else getattr(c, "__name__", repr(c))): (
                get_calibrator(c)
            )
            for c in calibrators
        }

    n = x_arr.shape[0]
    mu1 = np.full(n, np.nan)
    mu0 = np.full(n, np.nan)
    e_hat = np.full(n, np.nan)
    e_cal = {name: np.full(n, np.nan) for name in calibrator_map}

    folds = _random_split(n, n_folds, rng)
    for k, idx_test in enumerate(folds):
        idx_train = _complement(folds, k)
        w_train, w_test = w_arr[idx_train], w_arr[idx_test]
        if min(w_train.sum(), (1 - w_train).sum()) == 0 or (
            min(w_test.sum(), (1 - w_test).sum()) == 0
        ):
            warnings.warn(
                f"Fold {k} skipped: a treatment group is empty in its training "
                "or test sample.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        x_train, x_test = x_arr[idx_train], x_arr[idx_test]
        y_train = y_arr[idx_train]
        treated = w_train == 1

        model = clone(model_outcome_treated)
        model.fit(x_train[treated], y_train[treated])
        mu1[idx_test] = model.predict(x_test)

        model = clone(model_outcome_not_treated)
        model.fit(x_train[~treated], y_train[~treated])
        mu0[idx_test] = model.predict(x_test)

        model = clone(model_propensity)
        model.fit(x_train, w_train)
        e_test = np.asarray(model.predict_proba(x_test)[:, 1], dtype=float)
        e_hat[idx_test] = e_test

        if calibrator_map:
            calibrated = _calibrate_fold(
                e_test, w_test, calibrator_map, n_calibration_folds, rng
            )
            for name, values in calibrated.items():
                e_cal[name][idx_test] = values

    return NuisancePredictions(
        outcome_treated=mu1,
        outcome_not_treated=mu0,
        propensity=e_hat,
        calibrated_propensity=e_cal,
        folds=folds,
    )


def aipw_scores(
    y: ArrayLike,
    w: ArrayLike,
    outcome_treated: ArrayLike,
    outcome_not_treated: ArrayLike,
    propensity: ArrayLike,
    normalize_weights: bool = False,
    trim: float = 1e-10,
) -> FloatArray:
    r"""Compute the doubly robust (AIPW) scores of the average treatment effect.

    The score of observation :math:`i` is

    .. math::

        \hat\mu_1(x_i) - \hat\mu_0(x_i)
        + \frac{w_i}{\hat e(x_i)} (y_i - \hat\mu_1(x_i))
        - \frac{1 - w_i}{1 - \hat e(x_i)} (y_i - \hat\mu_0(x_i)),

    whose mean is the DML estimate of the average treatment effect.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Outcome.
    w : array-like of shape (n_samples,)
        Binary treatment indicator.
    outcome_treated : array-like of shape (n_samples,)
        Predicted outcome under treatment.
    outcome_not_treated : array-like of shape (n_samples,)
        Predicted outcome without treatment.
    propensity : array-like of shape (n_samples,)
        Predicted (possibly calibrated) propensity score.
    normalize_weights : bool, default=False
        If ``True``, the inverse-propensity weights of each treatment group
        are normalised to have mean one (Hajek-type weights).
    trim : float, default=1e-10
        Propensity scores are clipped to ``[trim, 1 - trim]``.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        AIPW scores; ``NaN`` where any input is ``NaN``.
    """
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(w, dtype=float)
    mu1 = np.asarray(outcome_treated, dtype=float)
    mu0 = np.asarray(outcome_not_treated, dtype=float)
    e = np.clip(np.asarray(propensity, dtype=float), trim, 1.0 - trim)

    weight_treated = w_arr / e
    weight_not_treated = (1.0 - w_arr) / (1.0 - e)
    if normalize_weights:
        weight_treated = weight_treated / np.nanmean(weight_treated)
        weight_not_treated = weight_not_treated / np.nanmean(weight_not_treated)

    scores = (
        mu1 - mu0 + weight_treated * (y_arr - mu1) - weight_not_treated * (y_arr - mu0)
    )
    return np.asarray(scores, dtype=np.float64)


def _ate_from_scores(scores: FloatArray) -> ATEResult:
    """Aggregate AIPW scores into an ATE estimate and its standard error."""
    valid = ~np.isnan(scores)
    n_obs = int(valid.sum())
    if n_obs == 0:
        msg = "No valid scores: every cross-fitting fold was skipped."
        raise RuntimeError(msg)
    estimate = float(np.mean(scores[valid]))
    std_error = float(np.sqrt(np.var(scores[valid]) / n_obs))
    return ATEResult(estimate=estimate, std_error=std_error, n_obs=n_obs)


class CalibratedDML:
    """DML estimator of the ATE with calibrated propensity scores.

    The average treatment effect is estimated with the doubly robust (AIPW)
    score, where the nuisance functions are estimated by cross-fitting and
    the out-of-fold propensity scores are calibrated within each held-out
    fold before entering the inverse-propensity weights.

    Parameters
    ----------
    model_outcome_treated : scikit-learn regressor
        Unfitted model for the outcome of the treated.
    model_propensity : scikit-learn classifier
        Unfitted classifier with a ``predict_proba`` method.
    model_outcome_not_treated : scikit-learn regressor, optional
        Unfitted model for the outcome of the non-treated. Defaults to a
        clone of ``model_outcome_treated``.
    calibration : str, callable or None, default="platt_scaling"
        Calibration method for the propensity score: a name from
        :data:`ps_calibrated_dml.calibration.CALIBRATORS`, a callable with the
        signature ``calibrator(p_cal, w_cal, p_new)``, or ``None`` for the
        standard (uncalibrated) DML estimator.
    normalize_weights : bool, default=False
        Normalise the inverse-propensity weights of each treatment group to
        have mean one.
    n_folds : int, default=2
        Number of cross-fitting folds.
    n_calibration_folds : int, default=2
        Number of folds used to cross-calibrate within each held-out fold.
    trim : float, default=1e-10
        Propensity scores are clipped to ``[trim, 1 - trim]``.
    random_state : int, numpy.random.RandomState or None, default=None
        Controls the random sample splits. ``None`` uses numpy's global
        random state.

    Attributes
    ----------
    result_ : ATEResult
        Estimate, standard error and number of observations used.
    ate_ : float
        Point estimate of the average treatment effect.
    std_error_ : float
        Standard error of the estimate.
    scores_ : numpy.ndarray of shape (n_samples,)
        AIPW scores of the observations.
    nuisances_ : NuisancePredictions
        Out-of-fold nuisance predictions.
    propensity_ : numpy.ndarray of shape (n_samples,)
        Propensity scores used in the weights (calibrated if requested).

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    >>> from ps_calibrated_dml import CalibratedDML
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(1000, 3))
    >>> w = rng.binomial(1, 1 / (1 + np.exp(-x[:, 0])))
    >>> y = x[:, 0] + w + rng.normal(size=1000)
    >>> dml = CalibratedDML(
    ...     RandomForestRegressor(min_samples_leaf=20, random_state=0),
    ...     RandomForestClassifier(min_samples_leaf=20, random_state=0),
    ...     calibration="platt_scaling",
    ...     random_state=0,
    ... ).fit(y, w, x)
    >>> lower, upper = dml.result_.conf_int()
    >>> bool(lower < 1 < upper)
    True
    """

    def __init__(
        self,
        model_outcome_treated: Regressor,
        model_propensity: Classifier,
        model_outcome_not_treated: Regressor | None = None,
        calibration: str | Calibrator | None = "platt_scaling",
        normalize_weights: bool = False,
        n_folds: int = 2,
        n_calibration_folds: int = 2,
        trim: float = 1e-10,
        random_state: RandomState = None,
    ) -> None:
        self.model_outcome_treated = model_outcome_treated
        self.model_propensity = model_propensity
        self.model_outcome_not_treated = model_outcome_not_treated
        self.calibration = calibration
        self.normalize_weights = normalize_weights
        self.n_folds = n_folds
        self.n_calibration_folds = n_calibration_folds
        self.trim = trim
        self.random_state = random_state

    def fit(self, y: ArrayLike, w: ArrayLike, x: ArrayLike) -> CalibratedDML:
        """Estimate the average treatment effect.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Outcome.
        w : array-like of shape (n_samples,)
            Binary treatment indicator.
        x : array-like of shape (n_samples, n_features)
            Covariates.

        Returns
        -------
        CalibratedDML
            The fitted estimator.
        """
        if self.n_folds < 2:
            msg = f"n_folds must be at least 2, got {self.n_folds}."
            raise ValueError(msg)
        if self.calibration is not None and self.n_calibration_folds < 2:
            msg = (
                "n_calibration_folds must be at least 2, got "
                f"{self.n_calibration_folds}."
            )
            raise ValueError(msg)

        model_not_treated = (
            self.model_outcome_treated
            if self.model_outcome_not_treated is None
            else self.model_outcome_not_treated
        )
        calibrators = {} if self.calibration is None else {"cal": self.calibration}
        y_arr, w_arr, x_arr = _check_inputs(y, w, x)

        self.nuisances_ = cross_fit_nuisances(
            y_arr,
            w_arr,
            x_arr,
            model_outcome_treated=self.model_outcome_treated,
            model_outcome_not_treated=model_not_treated,
            model_propensity=self.model_propensity,
            calibrators=calibrators,
            n_folds=self.n_folds,
            n_calibration_folds=self.n_calibration_folds,
            random_state=self.random_state,
        )
        self.propensity_ = (
            self.nuisances_.propensity
            if self.calibration is None
            else self.nuisances_.calibrated_propensity["cal"]
        )
        self.scores_ = aipw_scores(
            y_arr,
            w_arr,
            self.nuisances_.outcome_treated,
            self.nuisances_.outcome_not_treated,
            self.propensity_,
            normalize_weights=self.normalize_weights,
            trim=self.trim,
        )
        self.result_ = _ate_from_scores(self.scores_)
        self.ate_ = self.result_.estimate
        self.std_error_ = self.result_.std_error
        return self

    def summary(self, alpha: float = 0.05) -> str:
        """Format the estimation result as a short text table.

        Parameters
        ----------
        alpha : float, default=0.05
            Significance level of the reported confidence interval.

        Returns
        -------
        str
            Human-readable summary.

        Raises
        ------
        RuntimeError
            If the estimator has not been fitted yet.
        """
        if not hasattr(self, "result_"):
            msg = "The estimator has not been fitted yet; call `fit` first."
            raise RuntimeError(msg)
        return self.result_.summary(alpha)
