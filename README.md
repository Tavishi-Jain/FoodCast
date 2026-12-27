# FoodCast

FoodCast is a Streamlit application for exploring donation time series and producing
calendar-based forecasts. It is an ML engineering demonstration, not a claim of
production forecasting performance.

## Forecasting methodology

- The date and amount columns are required.
- Data is sorted chronologically; same-date duplicate rows are collapsed by keeping
  the last row. Distinct dates within an aggregation period are summed.
- Optional weekly, bi-weekly, or monthly aggregation is explicit.
- Missing periods are rejected rather than converted into zero donations.
- Preprocessing and feature generation are separate from model training.
- Training, rolling-origin evaluation, holdout prediction, and recursive inference
  share `build_causal_feature_row()` and `build_causal_features()`.
- XGBoost uses `t`, `lag1`, `lag4`, `roll4`, `roll12`, month, quarter, and festival
  features derived only from prior observations.
- The current target and future observations are not used as features.
- The 74-row sample is split chronologically into 44 training, 15 validation,
  and 15 holdout observations.
- The validation set is used only to compare the last-value baseline and XGBoost.
- The final holdout is not used for model selection.
- Rolling-origin evaluation refits or retrains the model at each holdout origin
  and compares both models over the identical observations and horizon.
- Recursive multi-step forecasts use only previously observed or predicted history.
- Forecast uncertainty intervals are unavailable and are not displayed.

The implementation does not use shuffled splits or target-containing rolling features.

## Dataset limitations

The only bundled dataset is `data/sample_donations.csv`. It has 74 weekly records
from 2023-01-01 through 2024-05-26. It contains no missing values or duplicate dates.
The repository does not establish the original source or license for the sample.
It should therefore be treated as an illustrative demo dataset, not as evidence of
real NGO outcomes.

The 74-row sample is too small for confident seasonal or multi-year model claims.
Seasonal-naive periods are not used unless enough historical cycles are available.

## Installation

Use Python 3.11 for the Docker-compatible environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

`requirements.txt` pins the direct Python dependencies. Artifacts also record
exact Python, XGBoost, pandas, NumPy, and joblib versions; loading requires those
runtime versions to match the artifact metadata.

## Run

```bash
streamlit run app.py
```

Docker:

```bash
docker build -t foodcast .
docker run --rm -p 7860:7860 foodcast
```

## Tests

```bash
python -m pytest -q
python -m compileall -q app.py predict.py forecasting.py train_model.py pages utils tests
python -m pip check
```

Tests cover data validation, chronological splitting, causal feature generation,
training/inference parity, naive horizons, missing-date policy, artifact
compatibility, metric handling, and rolling-origin XGBoost behavior.

## Independent training and evaluation

The original bundled dataset can be evaluated without Streamlit:

```bash
python train_model.py --data data/sample_donations.csv --freq W --horizon 1
python train_model.py --data data/sample_donations.csv --freq W --horizon 12
```

The command reports validation and holdout metrics, prints split boundaries,
and writes a compatible XGBoost artifact and metadata:

- `artifacts/foodcast_xgboost.joblib`
- `artifacts/foodcast_xgboost.json`
- `artifacts/foodcast_xgboost.manifest.json`

Artifacts are generated local outputs and ignored by Git; do not commit the
environment-sensitive model binary or its generated metadata/manifest. The
training command can recreate them from the bundled CSV. Metadata records model
identity/version, exact library/runtime versions, training-data fingerprint,
feature names/order/schema, aggregation policy, training date range/configuration,
split date boundaries, frequency/horizon, evaluation methodology/metrics, and
training timestamp. The manifest contains SHA-256 checksums for the model and
metadata to detect incomplete or corrupted files.

The dataset fingerprint is SHA-256 over canonical validated date/amount records
after duplicate-date handling and requested aggregation, together with the
frequency, aggregation policy, and feature-schema version. File names, row count,
and horizon alone are not used as identity. The loader rejects artifacts with a
different fingerprint, frequency, horizon, feature schema, model identity,
runtime versions, or invalid manifest.

The Streamlit app only reuses an artifact that passes all compatibility checks
for the active dataset. If an artifact is missing or incompatible, FoodCast
reports rejection and trains for the current dataset when sufficient records
exist; it never serves a bundled-sample model for another uploaded dataset.
Displayed evaluation metrics are recomputed for the active dataset under the
current chronological rolling-origin evaluation.

For the one-step weekly holdout, independent rolling-origin reproduction produced:

| Model | RMSE | MAE | MAPE |
|---|---:|---:|---:|
| Naive last value | ₹2,715.76 | ₹2,593.33 | 6.1762% |
| XGBoost | ₹3,482.89 | ₹2,694.97 | 6.2043% |

The naive baseline outperformed XGBoost on this 15-observation holdout.
The 74-row sample is too small for a robust multi-year generalization claim.

At the maximum default display horizon of 12 weekly periods, the four available
12-step holdout origins produced:

| Model | RMSE | MAE | MAPE |
|---|---:|---:|---:|
| Naive last value | ₹14,623.24 | ₹13,404.17 | 29.1876% |
| XGBoost | ₹13,821.94 | ₹11,887.04 | 25.7652% |

This longer-horizon result has only four rolling origins and must not be
interpreted as robust evidence. It should be used only to compare the explicit
selected horizon; one-step and 12-step evaluation results are not interchangeable.

## Model comparison

The app compares a last-value baseline against causal-feature XGBoost. ARIMA,
Prophet, and a neural model are not reported as trained models unless a genuine
implementation and compatible dependency are available. The campaign predictor
is an explicitly synthetic rules exercise, not a calibrated real-campaign model.
The donor-churn module is aggregate-count heuristic analysis, not a trained
donor-level classifier.

## Verification environment

The current implementation was tested on the available Python 3.14.5 environment;
the complete test suite, compilation, training/evaluation for horizons 1 and 12,
artifact save/load/inference, Streamlit health check, and `pip check` passed there.
Python 3.11 was not installed in that environment, so the pinned dependency set
has not been verified under the documented Python 3.11 runtime. Docker CLI was
available, but the Docker Desktop Linux daemon was unavailable, so no image build
or container health check is claimed.

## Known limitations

- Uploaded CSV quality and cadence are the user's responsibility.
- Same-date duplicates keep the final sorted row; this policy may discard
  earlier same-date values. Missing periods are rejected rather than filled with
  zero, because absence of a record does not establish zero activity.
- The bundled data may not represent a real organization or currency domain.
- Model comparison does not establish out-of-sample generalization on unseen
  organizations or future years.
- The original source and license for the bundled sample cannot be verified.
- No authentication, privacy controls, or CRM integration is included.
- Do not upload sensitive donor records to a public demo instance.
