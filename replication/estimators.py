"""Comparison of DML with and without propensity score calibration.

Thin wrapper around :mod:`ps_calibrated_dml` that estimates the ATE with every
calibration method on the same cross-fitting splits, as in the paper.
"""

from __future__ import annotations

import numpy as np

from ps_calibrated_dml import CALIBRATORS, aipw_scores, cross_fit_nuisances


def estimate_ate(
    y: np.ndarray,
    w: np.ndarray,
    x: np.ndarray,
    model_reg_treated,
    model_reg_not_treated,
    model_propensity,
    e: np.ndarray | None = None,
    nfolds: int = 2,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Estimate the ATE with DML, each calibrated DML and reweighted DML.

    Returns a matrix with one row per approach and one column per metric,
    the approach names and the metric names.
    """
    nuis = cross_fit_nuisances(
        y,
        w,
        x,
        model_reg_treated,
        model_reg_not_treated,
        model_propensity,
        calibrators=list(CALIBRATORS),
        n_folds=nfolds,
    )
    approach_names = ["DML"] + [name.upper() for name in CALIBRATORS] + ["REWEIGHT_DML"]
    # propensity scores used by each approach (columns)
    w_pred = np.column_stack(
        [nuis.propensity] + [nuis.calibrated_propensity[c] for c in CALIBRATORS]
    )
    w_pred_all = np.column_stack((w_pred, nuis.propensity))
    normalize = [False] * w_pred.shape[1] + [True]
    tau = np.column_stack(
        [
            aipw_scores(
                y,
                w,
                nuis.outcome_treated,
                nuis.outcome_not_treated,
                w_pred_all[:, j],
                normalize_weights=normalize[j],
            )
            for j in range(w_pred_all.shape[1])
        ]
    )
    n_approaches = tau.shape[1]
    ate = np.nanmean(tau, axis=0)
    ate_variance = np.nanvar(tau, axis=0) / np.sum(~np.isnan(tau), axis=0)

    y_error = y - nuis.outcome_treated * w - nuis.outcome_not_treated * (1 - w)

    def rep(value: float) -> np.ndarray:
        return np.full(n_approaches, value)

    brier = np.mean((w[:, np.newaxis] - w_pred_all) ** 2, axis=0)
    columns = [
        ate,
        ate_variance,
        rep(np.mean(y_error**2)),
        rep(np.mean(y_error[w == 1] ** 2)),
        rep(np.mean(y_error[w == 0] ** 2)),
        rep(np.var(y)),
        brier,
        rep(np.var(w)),
    ]
    evaluation_names = [
        "ate",
        "ate_variance",
        "mse",
        "mse_treated",
        "mse_not_treated",
        "var_y",
        "brier",
        "var_w",
    ]
    if e is not None:
        columns += [
            np.mean((e[:, np.newaxis] - w_pred_all) ** 2, axis=0),
            np.mean(e[:, np.newaxis] - w_pred_all, axis=0),
            rep(np.var(w_pred)),
        ]
        evaluation_names += ["mse_e", "bias_e", "var_e"]
    return np.stack(columns, axis=1), approach_names, evaluation_names
