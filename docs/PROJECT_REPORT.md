# FoodCast Project Report

## Problem and intended users

FoodCast is an exploratory dashboard for teams that want to inspect donation history and compare a simple time-series baseline with an XGBoost forecast. The interface names nonprofits, CSR teams, religious organisations, individual fundraisers, and crowdfunding platforms as intended audiences. It does not establish that these users have validated forecasting evidence or that its outputs are suitable for financial decisions.

The primary problem addressed is access to a small, reproducible workflow for loading donation records, summarizing them, and exploring forecasts and historical patterns. The bundled CSV is explicitly a demonstration dataset, not verified nonprofit performance.

## Goals and out of scope

The application aims to:

- load a bundled or uploaded CSV and let users map date and amount fields;
- summarize donation records and expose forecast and comparison outputs;
- compare a last-observation baseline and causal-feature XGBoost forecasts;
- provide separate historical or rule-based views for seasonality, donation dips, and donor counts; and
- disclose where results come from synthetic labels, heuristics, or fallback calculations.

The code does not connect to a CRM or external data API, authenticate users, validate a campaign-ROI model, or train on verified campaign outcomes. It is not a donor-level churn model or a future-drought prediction service. The repository describes no access-control or privacy layer; a public deployment should not receive sensitive donor records.

## Architecture

```mermaid
flowchart TD
    Sample["Bundled CSV"] --> UI["Streamlit app and pages"]
    Upload["Uploaded CSV"] --> Mapping["Column mapping and cleaning"]
    Mapping --> UI
    UI --> ForecastPage["Forecast and comparison pages"]
    ForecastPage --> Predict["predict.py"]
    Predict --> Validate["forecasting.py: validation and aggregation"]
    Validate --> Features["Causal lag and calendar features"]
    Features --> XGB["XGBoost"]
    Validate --> Baseline["Last-value naive baseline"]
    XGB --> Evaluation["Chronological rolling-origin evaluation"]
    Baseline --> Evaluation
    UI --> Rules["Seasonality, drought, donor-count rules"]
    UI --> Campaign["Random Forest trained on synthetic labels"]
    Train["train_model.py"] --> Validate
    Train --> Artifact["Versioned model artifact and metadata"]
    Artifact --> Predict
    UI --> CSV["Downloadable CSV reports"]
```

`app.py` routes the Streamlit interface to page modules. Upload mapping is handled in `pages/upload.py`; `predict.py` coordinates forecasting and the illustrative rule-based functions; `forecasting.py` owns validation, aggregation, causal features, chronological splits, metrics, and model-artifact compatibility checks. `train_model.py` is a separate command-line training and evaluation path. Forecast and comparison pages offer CSV downloads. Model artifacts are local files, not a hosted service.

## Data source, size, preparation, and limitations

The repository contains `data/sample_donations.csv`: 74 rows and six columns (`date`, `amount`, `donors`, `campaign`, `category`, `region`), dated 2023-01-01 through 2024-05-26. The observed amount range is 8,900–61,200; the file does not identify a currency. The current file has no missing cells or duplicate dates. Its original source and license are not established in the repository.

Uploaded CSVs are parsed and mapped to internal date and amount fields. Amount parsing removes non-numeric formatting characters; invalid dates and amounts and non-positive amounts are dropped. Invalid, non-finite, or negative donor counts are excluded from donor calculations. The forecasting validator independently requires at least ten valid observations, converts date and amount values, removes invalid and non-positive records, sorts chronologically, and keeps the last row for duplicate dates. Forecasting aggregates amount by week, two-week period, or month and sums supplied donor counts where applicable. Empty aggregation periods are marked missing and rejected rather than treated as zero donations.

These rules are not a substitute for source-data verification: the CSV does not document a currency, collection process, or population. Aggregation may conceal within-period changes, and the observed period count can be too small to support reliable holdout comparisons, especially for monthly or long-horizon forecasts. Uploaded data is held in Streamlit session state; the code does not provide authentication or durable data governance.

## Design decisions evidenced in the repository

- **Keep a naive comparator.** The last-value model repeats the most recent observation; XGBoost is evaluated alongside it. A more complex model is not assumed to be useful merely because it is machine learning. This adds evaluation work but provides a transparent baseline.
- **Preserve time order and causal inputs.** Chronological train/validation/holdout partitions and expanding rolling origins avoid shuffled time-series evaluation. Lag and rolling features use history available before each target; multi-step inference updates its history recursively. This reduces leakage risk but does not overcome limited sample size.
- **Reject unobserved periods.** Empty aggregation bins are not silently filled with zero. That avoids asserting that missing records mean zero donations, but users with gaps cannot forecast until the input is addressed.
- **Separate forecasts from demonstrations.** Drought flags and seasonal spikes use fixed rules; donor trends use supplied counts; campaign predictions use synthetic training labels. The pages disclose these methods. This makes the demos inspectable but does not support causal, calibrated, or production claims.
- **Check artifacts against their data and runtime.** Model artifacts carry dataset fingerprints, feature and training metadata, and file hashes, and are rejected when compatibility checks fail. This reduces accidental reuse of an artifact trained for different data or versions; it does not make an artifact from untrusted storage safe to load.

The source does not explain why the selected festival months, seasonal-spike cutoff, drought Z-score thresholds, and several donor-count heuristics were chosen. The forecasting page currently exposes XGBoost; ARIMA, Prophet, and an LSTM placeholder also appear in `predict.py`, but are not selectable in that page.

## Testing and observed results

The following commands were run before the report and README were edited:

| Command | Observed result |
|---|---|
| `python --version` | `Python 3.14.5` |
| `python -m pip check` | `No broken requirements found.` |
| `python -m pytest -q` | `34 passed in 22.94s` |
| `python -m streamlit run app.py --server.headless true --server.port 8765` | Server started; `GET http://localhost:8765/_stcore/health` returned `HTTP 200: ok`. |

The pytest suite includes a Streamlit `AppTest` startup check, forecasting validation and split tests, artifact compatibility tests, and page-disclosure checks. The repository's CI workflow specifies Python 3.11, while this run used Python 3.14.5; this run is not evidence of a clean install from the lock file or a CI run. Docker was not built as part of this report. The numeric performance tables already in the README were not independently recalculated during this run.

Reproduction commands from the repository root:

```powershell
python -m pip check
python -m pytest -q
python -m streamlit run app.py --server.headless true --server.port 8765
```

For the runtime check, request `http://localhost:8765/_stcore/health` while the last command is running.

## Known limitations and failure cases

- **Low-history donor estimate:** `predict_donor_churn` returns 15% churn and 85% retention when fewer than three monthly buckets exist, despite labeling the method insufficient for estimation. A local reproduction with ten daily records in one month returned those numeric estimates and zero at-risk donors. The displayed values are not estimated from adequate history.
- **Donor-count aggregation:** `aggregate_monthly` applies `nunique` to the `donors` column. In the bundled CSV, that column contains row-level numeric counts, so monthly aggregation counts distinct count values rather than summing counts or tracking donor identities. The churn heuristic then uses this derived series; its result may not represent donor churn.
- **Campaign fallback identity:** `predict_campaign_success` catches any exception and computes a deterministic heuristic, but its result still identifies the model as “Random Forest.” A failure can therefore be presented under the wrong method name.
- **Forecast fallback:** `forecast_xgboost` catches errors and substitutes an exponential-smoothing-style fallback. The forecast page displays a fallback warning, but the returned forecast is not an XGBoost result.
- **Thin evaluation evidence:** the bundled monthly holdout has only one four-period rolling origin and the bi-weekly holdout has four, as previously documented in the README. Such small counts are not reliable evidence of generalization.
- **Unverified provenance and rationale:** dataset source/license and currency are absent. Several thresholds and calendar assumptions are hard-coded without an explanation in code or docs. Existing README metrics and the stated prior Python 3.11.16 test run were not verified in the current run.
- **Operational scope:** authentication, privacy controls, CRM integration, and deployment hardening are not implemented or evaluated here.

## Next steps

1. Establish and document the sample dataset's source, license, currency, and whether it is synthetic or representative.
2. Decide how to report insufficient donor history and campaign-model failures; add focused regression tests for the chosen behavior.
3. Document and review the rationale for calendar features and thresholds with domain owners, or make clear that they are illustrative assumptions.
4. Reproduce the documented performance results in the supported Python 3.11 locked environment and record fold counts alongside metrics.
5. Before any public use, define authentication, retention, access, and sensitive-data handling requirements.
