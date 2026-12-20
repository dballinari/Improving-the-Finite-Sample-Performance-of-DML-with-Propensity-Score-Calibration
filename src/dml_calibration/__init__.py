"""Double/debiased machine learning with propensity score calibration.

This package implements the DML estimator of the average treatment effect
with calibrated propensity scores proposed in "Improving the Finite Sample
Performance of Double/Debiased Machine Learning with Propensity Score
Calibration".
"""

from importlib.metadata import PackageNotFoundError, version

from dml_calibration.calibration import CALIBRATORS, get_calibrator
from dml_calibration.estimator import (
    ATEResult,
    CalibratedDML,
    NuisancePredictions,
    aipw_scores,
    cross_fit_nuisances,
)

try:
    __version__ = version("dml-calibration")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"

__all__ = [
    "CALIBRATORS",
    "ATEResult",
    "CalibratedDML",
    "NuisancePredictions",
    "__version__",
    "aipw_scores",
    "cross_fit_nuisances",
    "get_calibrator",
]
