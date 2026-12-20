"""Logistic regression with box constraints on the coefficients."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

Bound = tuple[float | None, float | None]


class ConstrainedLogisticRegression:
    """Maximum-likelihood logistic regression with bounded coefficients.

    The coefficients are estimated with L-BFGS-B, which allows lower and
    upper bounds on every coefficient. This is used, for instance, to force
    the slope of Platt scaling to be non-negative.

    Parameters
    ----------
    include_intercept : bool, default=False
        Whether to add an (unconstrained by default) intercept to the model.

    Attributes
    ----------
    coef_ : numpy.ndarray of shape (n_features,)
        Estimated slope coefficients. Only available after :meth:`fit`.
    intercept_ : float
        Estimated intercept (``0.0`` if ``include_intercept=False``). Only
        available after :meth:`fit`.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(500, 1))
    >>> y = (rng.uniform(size=500) < 1 / (1 + np.exp(-2 * x[:, 0]))).astype(int)
    >>> clf = ConstrainedLogisticRegression(include_intercept=True)
    >>> clf = clf.fit(x, y, bounds=[(0.0, None)])
    >>> bool(clf.coef_[0] >= 0)
    True
    """

    def __init__(self, include_intercept: bool = False) -> None:
        self.include_intercept = include_intercept

    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        bounds: Sequence[Bound] | None = None,
    ) -> ConstrainedLogisticRegression:
        """Fit the model by constrained maximum likelihood.

        Parameters
        ----------
        x : array-like of shape (n_samples, n_features)
            Predictors.
        y : array-like of shape (n_samples,)
            Binary response taking values 0 and 1.
        bounds : sequence of (float or None, float or None), optional
            Bounds ``(lower, upper)`` for the coefficients; use ``None`` for
            no bound. If ``include_intercept=True`` and one bound fewer than
            the number of coefficients is given, the intercept is left
            unconstrained and the bounds apply to the slopes.

        Returns
        -------
        ConstrainedLogisticRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If the number of bounds does not match the number of coefficients.
        """
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, np.newaxis]

        if self.include_intercept:
            x_arr = np.column_stack((np.ones(x_arr.shape[0]), x_arr))

        n_coef = x_arr.shape[1]
        bounds_list: list[Bound] | None = None
        if bounds is not None:
            bounds_list = list(bounds)
            if self.include_intercept and len(bounds_list) == n_coef - 1:
                bounds_list = [(None, None), *bounds_list]
            if len(bounds_list) != n_coef:
                msg = (
                    f"Expected {n_coef} bounds (one per coefficient), "
                    f"got {len(bounds_list)}."
                )
                raise ValueError(msg)

        coef = minimize(
            self._objective,
            x0=np.zeros(n_coef),
            args=(x_arr, y_arr),
            jac=self._jac,
            method="L-BFGS-B",
            bounds=bounds_list,
        ).x

        if self.include_intercept:
            self.intercept_ = float(coef[0])
            self.coef_ = coef[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = coef
        return self

    def predict_proba(self, x: ArrayLike) -> NDArray[np.float64]:
        r"""Predict the probability that the response equals one.

        Parameters
        ----------
        x : array-like of shape (n_samples, n_features)
            Predictors.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted probabilities :math:`P(y = 1 \mid x)`.

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        """
        if not hasattr(self, "coef_"):
            msg = "The model has not been fitted yet; call `fit` first."
            raise RuntimeError(msg)
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, np.newaxis]
        g = x_arr @ self.coef_ + self.intercept_
        return np.asarray(1.0 / (1.0 + np.exp(-g)), dtype=np.float64)

    @staticmethod
    def _objective(
        coef: NDArray[np.float64], x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> float:
        """Negative log-likelihood of the logistic model."""
        g = x @ coef
        return float(-np.sum(y * g - np.logaddexp(0.0, g)))

    @staticmethod
    def _jac(
        coef: NDArray[np.float64], x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Gradient of the negative log-likelihood."""
        g = x @ coef
        return np.asarray(-(x.T @ (y - 1.0 / (1.0 + np.exp(-g)))), dtype=np.float64)
