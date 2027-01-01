# FoodCast

FoodCast is a Streamlit application for exploring donation time series. It compares
a last-value baseline with an XGBoost forecast and includes separate rule-based
views for historical patterns. Its bundled CSV is a demo, not evidence of real
nonprofit performance.

See the [project report](docs/PROJECT_REPORT.md) for the architecture, data
handling, evidence review, known failure cases, and open questions.

## Problem

Fundraising teams may want to inspect donation history and compare a simple
forecast with a machine-learning model. FoodCast provides an interactive,
reproducible demonstration of that workflow; it is not a validated planning or
campaign-ROI system.

## Features

- Load the bundled demo CSV or upload a CSV and map its date and amount columns.
- Review donation summaries and download forecast, drought, and model-comparison
  CSV reports.
- Forecast weekly, bi-weekly, or monthly totals with XGBoost; the default is four
  periods so the bundled dataset can support the same horizon at each frequency.
- Compare XGBoost with a last-value naive baseline on the same chronological
  rolling-origin holdout.
- View rule-based monthly Z-score alerts and historical month-of-year comparisons.
- View donor-count heuristics only when donor counts are present in the data.
- Try a campaign exercise whose Random Forest is trained on synthetic labels.

The rule-based pages are not machine-learning forecasts. The campaign exercise is
not trained on observed campaign outcomes. The app labels these limitations in
the relevant pages.

## Architecture

```mermaid
flowchart TD
    User --> UI["Streamlit UI: app.py"]
    CSV["Uploaded CSV or bundled demo"] --> UI
    UI --> Upload["Upload and column mapping"]
    UI --> Forecast["Forecast and model comparison pages"]
    Forecast --> Predict["predict.py"]
    Predict --> Validate["forecasting.py: validation and aggregation"]
    Validate --> Features["Causal lag and calendar features"]
    Features --> XGB["XGBoost"]
    Validate --> Naive["Last-value naive baseline"]
    XGB --> Evaluation["Chronological rolling-origin evaluation"]
    Naive --> Evaluation
    UI --> Rules["Drought, seasonal, and donor-count rules"]
    UI --> Campaign["Synthetic-label campaign exercise"]
    Training["train_model.py"] --> Features
    Training --> Artifacts["Local model artifacts"]
```

`app.py` routes between Streamlit pages. `predict.py` coordinates forecasting
and the rule-based demonstrations; `forecasting.py` validates and aggregates
records, builds causal features, evaluates the naive and XGBoost models, and
checks model artifacts. `train_model.py` can independently train and evaluate
the XGBoost model. The application does not connect to a CRM or external data API.

## Setup

The pinned environment targets Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --require-hashes -r requirements.lock
```

Run the app:

```bash
streamlit run app.py
```

Docker builds install from the same hashed lock file:

```bash
docker build -t foodcast .
docker run --rm -p 7860:7860 foodcast
```

`requirements.txt` lists the direct pinned dependencies. `requirements.lock`
pins their transitive dependencies and hashes. To update dependencies, edit the
direct requirements and regenerate the lock with:

```bash
uv pip compile requirements.txt --python-version 3.11 --universal --generate-hashes --output-file requirements.lock
```

The current app requires no environment variables; `.env.example` documents
that no keys are configured.

## Usage

Start FoodCast, then load the demo dataset or upload a CSV with date and amount
columns. The upload page allows column mapping; donor counts and categorical
columns are optional. Missing donor counts are shown as unavailable rather than
being inferred from donation amounts.

On **Donation Forecast**, choose a frequency and forecast horizon. The default is
four periods because the bundled sample's chronological holdout is too short for
a sixteen-period evaluation at every frequency. More history is needed for
longer horizons. A failed or under-sized evaluation is identified as a fallback;
it is not shown as a trained XGBoost result.

On **Model Comparison**, the naive baseline remains visible next to XGBoost.
Seasonal summaries, drought alerts, donor-count trends, and the campaign
demonstration include disclosures describing their methods and data.

The CSV must contain valid date and positive amount observations. Same-date
duplicates are collapsed by keeping the last row. Empty aggregation periods are
not silently converted to zero donations; they are rejected for forecasting.

## Tests

Install from the lock file, check dependencies, and run the test suite:

```bash
python -m pip install --require-hashes -r requirements.lock
python -m pip check
python -m pytest -q
```

GitHub Actions runs the same locked installation and test suite on pushes and
pull requests.

## Measured results

The bundled CSV contains 74 weekly records dated 2023-01-01 through 2024-05-26.
After aggregation, the observed period counts and chronological splits were:

| Frequency | Periods | Train / validation / holdout | Four-period holdout origins |
|---|---:|---:|---:|
| Weekly | 74 | 44 / 15 / 15 | 12 |
| Bi-weekly | 38 | 23 / 8 / 7 | 4 |
| Monthly | 17 | 10 / 3 / 4 | 1 |

The following metrics were produced by the locked Python environment using
four-period rolling-origin holdouts on the bundled dataset. RMSE and MAE use the
CSV's amount units; MAPE is a percentage. The CSV does not specify a currency.

| Frequency | Model | RMSE | MAE | MAPE |
|---|---|---:|---:|---:|
| Weekly | Naive baseline | 6,055.82 | 4,804.17 | 11.05% |
| Weekly | XGBoost | 6,225.17 | 4,726.67 | 10.57% |
| Bi-weekly | Naive baseline | 22,227.28 | 18,268.75 | 23.38% |
| Bi-weekly | XGBoost | 23,089.68 | 19,282.30 | 23.81% |
| Monthly | Naive baseline | 39,570.25 | 38,850.00 | 22.58% |
| Monthly | XGBoost | 33,169.21 | 25,140.82 | 17.67% |

These are measurements on the bundled demo only, not estimates of future
performance. The monthly result uses one holdout origin and the bi-weekly result
uses four; neither supports a reliable generalization claim. A clean Windows
Python 3.11.16 environment installed the lock-selected dependencies with hash
checking, passed dependency validation, and passed all 34 tests in the complete
test suite. A Docker image build was not verified because the Docker Desktop
Linux daemon was unavailable.

## Limitations

- The sample's original source and license could not be verified. Treat it as
  illustrative demo data, not observed NGO performance.
- The sample has too little holdout history for a sixteen-period forecast at any
  frequency. At the four-period default, the monthly evaluation has only one
  rolling origin.
- XGBoost metrics are dataset- and horizon-specific; the app does not establish
  performance on other organizations or future years.
- Seasonal pages summarize past donation patterns and show a static illustrative
  calendar. They do not estimate campaign ROI.
- Drought alerts are monthly Z-score rules, not predictions of future droughts.
- Donor trends and churn are aggregate-count heuristics, not trained
  donor-level predictions. Donor metrics are unavailable if counts are omitted.
- The campaign exercise uses synthetic training labels and is not calibrated
  against actual campaign outcomes.
- The app has no authentication, privacy controls, or CRM integration. Do not
  upload sensitive donor records to a public deployment.
