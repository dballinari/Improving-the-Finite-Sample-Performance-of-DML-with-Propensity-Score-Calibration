# ps-calibrated-dml

Double/debiased machine learning (DML) for the average treatment effect with
**calibrated propensity scores**, as proposed in the paper "Improving the
Finite Sample Performance of Double/Debiased Machine Learning with Propensity
Score Calibration".

The nuisance functions are estimated by cross-fitting. Within each held-out
fold, the out-of-fold propensity scores are cross-calibrated before they enter
the inverse-propensity weights of the doubly robust (AIPW) score.

## Installation

```bash
pip install ps-calibrated-dml
```

## Usage

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from ps_calibrated_dml import CalibratedDML

rng = np.random.default_rng(0)
x = rng.normal(size=(2000, 5))
w = rng.binomial(1, 1 / (1 + np.exp(-x[:, 0])))
y = x[:, 0] + w + rng.normal(size=2000)

dml = CalibratedDML(
    model_outcome_treated=RandomForestRegressor(min_samples_leaf=20),
    model_propensity=RandomForestClassifier(min_samples_leaf=20),
    calibration="platt_scaling",
    random_state=0,
).fit(y, w, x)

print(dml.summary())
dml.ate_, dml.std_error_, dml.result_.conf_int(alpha=0.05)
```

### Calibration methods

| Name | Method |
| --- | --- |
| `"platt_scaling"` | Platt scaling (non-negative slope) |
| `"beta_scaling"` | Beta calibration (Kull et al., 2017) |
| `"isotonic_regression"` | Isotonic regression |
| `"temperature_scaling"` | Temperature scaling (Guo et al., 2017) |
| `"expectation_consistent"` | Expectation consistent calibration |
| `"venn_abers"` | Inductive Venn-ABERS predictors |

Pass `calibration=None` for standard DML, `normalize_weights=True` for
normalised (Hajek-type) weights, or any callable
`calibrator(p_cal, w_cal, p_new) -> np.ndarray` as a custom method.

The lower-level functions `cross_fit_nuisances` and `aipw_scores` let you
compare several calibration methods on the same cross-fitting splits.

## Releasing

Bump `version` in `pyproject.toml`, then publish a GitHub release tagged
`v<version>` (for example `v1.0.0`). The `Release` workflow runs the tests,
builds the sdist and wheel and uploads them to PyPI via Trusted Publishing.

## Development

The package uses a `src` layout, [ruff](https://docs.astral.sh/ruff/) for
PEP 8 linting, formatting and numpy-style docstring checks, and strict
[mypy](https://mypy.readthedocs.io/) for type hints. Hooks are run with
[prek](https://github.com/j178/prek), a fast drop-in replacement for
pre-commit that reads `.pre-commit-config.yaml`.

```bash
uv sync                    # or: pip install -e . --group dev
prek install               # install the git pre-commit hook
prek run --all-files       # run all hooks once
pytest                     # unit tests and doctests
```

## Replication

The code to replicate the simulation study and the empirical application is
in [`replication/`](replication). Install the package together with the
pinned replication dependencies, then run the scripts:

```bash
pip install -e . -r replication/requirements.txt
python replication/run_simulation.py         # see --help for arguments
python replication/run_empirical_example.py
```

The empirical application requires the "Swiss Active Labor Market Policy
Evaluation Dataset", which can be obtained from
https://doi.org/10.23662/FORS-DS-1203-1.
