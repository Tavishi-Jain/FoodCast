from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from predict import predict_donor_churn, preprocess_donations
from utils.helpers import summary_metrics


ROOT = Path(__file__).resolve().parents[1]


def _run_page(target, data=None):
    app = AppTest.from_file(str(ROOT / "app.py"))
    if data is not None:
        app.session_state["df"] = data
    app.session_state["nav_radio"] = target
    app.run(timeout=30)
    assert not app.exception
    return app


def _demo_data():
    return pd.read_csv(ROOT / "data" / "sample_donations.csv", parse_dates=["date"])


def test_rule_based_pages_disclose_their_method():
    for target, expected in [
        ("🚨 Drought Alert", "Rule-based alert"),
        ("🎉 Seasonal Insights", "Rule-based historical summary"),
    ]:
        app = _run_page(target, _demo_data())
        assert any(expected in message.value for message in app.info)


def test_campaign_page_discloses_synthetic_training_data():
    app = _run_page("🎯 Campaign Predictor")
    assert any("synthetic data" in message.value.lower() for message in app.info)


def test_forecast_summary_does_not_claim_to_be_ai_generated():
    app = _run_page("📈 Donation Forecast", _demo_data())

    assert any("Forecast Summary" in element.value for element in app.markdown)
    assert not any("AI-Generated Insights" in element.value for element in app.markdown)


def test_preprocessing_does_not_invent_missing_source_columns():
    data = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=12, freq="W"),
        "amount": [1000.0] * 12,
    })
    prepared = preprocess_donations(data)

    assert "donors" not in prepared.columns
    assert "category" not in prepared.columns
    assert "region" not in prepared.columns
    assert summary_metrics(prepared)["total_donors"] is None
    assert summary_metrics(prepared)["avg_donation"] is None
    assert predict_donor_churn(prepared)["churn_rate"] is None

    app = _run_page("👥 Donor Analytics", data)
    assert any("does not infer donor counts" in message.value for message in app.info)
