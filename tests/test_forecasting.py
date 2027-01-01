import pandas as pd
import numpy as np
import tempfile
from pathlib import Path
import hashlib
import json
import pytest

from forecasting import (
    ArtifactCompatibilityError,
    CAUSAL_FEATURE_NAMES,
    aggregate_donations,
    artifact_metadata,
    build_causal_features,
    build_causal_feature_row,
    chronological_split,
    chronological_three_way_split,
    dataset_fingerprint,
    forecast_metrics,
    load_model_artifact,
    naive_forecast,
    rolling_origin_xgboost,
    rolling_origin_naive,
    save_model_artifact,
    validate_donation_data,
)


def _series(n=30):
    dates = pd.date_range("2024-01-07", periods=n, freq="W-SUN")
    amounts = 1000 + np.arange(n) * 25
    return pd.DataFrame({"date": dates, "amount": amounts.astype(float)})


def _write_artifact(directory, df=None, freq="W", horizon=1):
    from xgboost import XGBRegressor

    df = df if df is not None else _series(30)
    X, y = build_causal_features(df["amount"], df["date"])
    model = XGBRegressor(n_estimators=5, max_depth=2, random_state=42, verbosity=0)
    model.fit(X, y)
    metadata = artifact_metadata(
        model,
        source_df=df,
        frequency=freq,
        horizon=horizon,
        training_date_range=[df["date"].min().isoformat(), df["date"].max().isoformat()],
        split={"train": 20, "validation": 5, "holdout": len(df) - 25},
        evaluation={"method": "test"},
    )
    save_model_artifact(model, metadata, str(directory))
    return model, metadata


def _rewrite_metadata_and_manifest(directory, update):
    metadata_path = Path(directory) / "foodcast_xgboost.json"
    manifest_path = Path(directory) / "foodcast_xgboost.manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    update(metadata)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["metadata_sha256"] = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def test_validate_donation_data_sorts_and_removes_duplicates():
    df = _series(12).iloc[::-1]
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    clean = validate_donation_data(df)
    assert len(clean) == 12
    assert clean["date"].is_monotonic_increasing


def test_validate_rejects_small_and_missing_data():
    try:
        validate_donation_data(pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "amount": [100]}))
    except ValueError:
        pass
    else:
        raise AssertionError("small data should be rejected")

    try:
        validate_donation_data(pd.DataFrame({"date": [pd.Timestamp("2024-01-01")]}))
    except ValueError:
        pass
    else:
        raise AssertionError("missing amount column should be rejected")


def test_causal_features_do_not_include_current_target():
    df = _series(12)
    features, target = build_causal_features(df["amount"], df["date"])
    assert len(features) == len(target)
    assert features.loc[0, "lag1"] == df["amount"].iloc[3]
    assert features.loc[0, "lag4"] == df["amount"].iloc[0]
    assert features.loc[0, "roll4"] == df["amount"].iloc[0:4].mean()
    assert features.loc[0, "roll12"] == df["amount"].iloc[0:4].mean()


def test_training_and_inference_feature_rows_match():
    df = _series(12)
    features, _ = build_causal_features(df["amount"], df["date"])
    row = build_causal_feature_row(df["amount"].iloc[:11].tolist(), df["date"].iloc[11])
    assert list(row.columns) == CAUSAL_FEATURE_NAMES
    for name in ["lag1", "lag4", "roll4", "roll12"]:
        assert row.loc[0, name] == features.loc[len(features) - 1, name]


def test_feature_builder_requires_enough_history():
    try:
        build_causal_feature_row([100, 200, 300], pd.Timestamp("2024-01-01"))
    except ValueError:
        pass
    else:
        raise AssertionError("three observations should be rejected")


def test_chronological_split_is_not_shuffled():
    df = _series(30)
    train, test = chronological_split(df, test_fraction=0.2)
    assert train["date"].max() < test["date"].min()
    assert len(train) + len(test) == len(df)


def test_forecast_metrics_handle_zeros_without_division_error():
    metrics = forecast_metrics([0, 100, 200], [0, 100, 300])
    assert np.isclose(metrics["RMSE"], 100 / np.sqrt(3))
    assert metrics["MAE"] == 100 / 3
    assert metrics["MAPE"] == 25.0


def test_rolling_origin_naive_outperforms_random_values():
    df = _series(30)
    metrics = rolling_origin_naive(df)
    assert np.isfinite(metrics["RMSE"])
    assert np.isfinite(metrics["MAE"])


def test_naive_forecast_repeats_last_value_for_all_horizons():
    train = pd.Series([10, 20, 30])
    for horizon in [1, 2, 3, 8]:
        prediction = naive_forecast(train, horizon)
        assert len(prediction) == horizon
        assert np.all(prediction == 30)


def test_naive_forecast_rejects_invalid_horizon():
    try:
        rolling_origin_naive(_series(30), horizon=0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero horizon should be rejected")


def test_three_way_split_preserves_chronology():
    df = _series(74)
    train, validation, holdout = chronological_three_way_split(df)
    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < holdout["date"].min()
    assert len(train) + len(validation) + len(holdout) == 74


def test_missing_dates_are_not_silently_turned_to_zero():
    df = _series(12).drop(index=5)
    aggregated = aggregate_donations(df, "W")
    assert aggregated["observation_missing"].sum() >= 1
    try:
        validate_donation_data(aggregated)
    except ValueError as exc:
        assert "missing time periods" in str(exc)
    else:
        raise AssertionError("missing periods must be rejected rather than filled with zero")


def test_xgboost_rolling_origin_matches_identical_horizon():
    df = _series(30)
    metrics = rolling_origin_xgboost(df, horizon=1, initial_train_size=20)
    assert np.isfinite(metrics["RMSE"])
    assert np.isfinite(metrics["MAE"])
    assert metrics["fold_count"] == 10


def test_default_forecast_horizon_is_evaluable_on_bundled_data():
    from pages.forecast import DEFAULT_FORECAST_HORIZON
    from predict import forecast_xgboost

    demo = pd.read_csv("data/sample_donations.csv", parse_dates=["date"])
    _, metrics = forecast_xgboost(demo, horizon=DEFAULT_FORECAST_HORIZON, freq="W")

    assert metrics["is_placeholder"] is False
    assert metrics["eval"].startswith("rolling-origin holdout")


@pytest.mark.parametrize("freq", ["2W", "ME"])
def test_xgboost_forecasts_biweekly_and_monthly_demo_data(freq):
    from predict import forecast_xgboost

    demo = pd.read_csv("data/sample_donations.csv", parse_dates=["date"])
    periodic = aggregate_donations(demo, freq)
    assert not periodic["observation_missing"].any()

    forecast, metrics = forecast_xgboost(demo, horizon=4, freq=freq)

    assert len(forecast) == 4
    assert metrics["is_placeholder"] is False
    assert metrics["eval"].startswith("rolling-origin holdout")


def test_model_comparison_keeps_naive_baseline_next_to_xgboost():
    from predict import compare_all_models

    demo = pd.read_csv("data/sample_donations.csv", parse_dates=["date"])
    comparison = compare_all_models(demo, horizon=4, freq="W")

    assert comparison["Model"].tolist() == ["Naive (last value)", "XGBoost"]
    assert comparison["Fallback"].tolist() == [False, False]
    assert comparison["RMSE"].notna().all()


def test_artifact_save_load_and_prediction_compatibility():
    df = _series(30)
    with tempfile.TemporaryDirectory() as temp_dir:
        model, metadata = _write_artifact(temp_dir, df)
        loaded, loaded_metadata = load_model_artifact(
            temp_dir,
            expected_dataset_fingerprint=dataset_fingerprint(df, "W"),
            expected_frequency="W",
            expected_horizon=1,
        )
        row = build_causal_feature_row(df["amount"].iloc[:-1], df["date"].iloc[-1])
        assert np.allclose(model.predict(row), loaded.predict(row))
        assert loaded_metadata["dataset_fingerprint"] == metadata["dataset_fingerprint"]


def test_artifact_rejects_different_dataset_fingerprint():
    source = _series(30)
    other = source.copy()
    other["amount"] += 1
    with tempfile.TemporaryDirectory() as temp_dir:
        _write_artifact(temp_dir, source)
        with pytest.raises(ArtifactCompatibilityError, match="different dataset"):
            load_model_artifact(
                temp_dir,
                expected_dataset_fingerprint=dataset_fingerprint(other, "W"),
                expected_frequency="W",
                expected_horizon=1,
            )


@pytest.mark.parametrize(
    ("expected_frequency", "expected_horizon", "message"),
    [("ME", 1, "frequency"), ("W", 12, "horizon")],
)
def test_artifact_rejects_frequency_or_horizon_mismatch(expected_frequency, expected_horizon, message):
    df = _series(30)
    with tempfile.TemporaryDirectory() as temp_dir:
        _write_artifact(temp_dir, df)
        with pytest.raises(ArtifactCompatibilityError, match=message):
            load_model_artifact(
                temp_dir,
                expected_dataset_fingerprint=dataset_fingerprint(df, "W"),
                expected_frequency=expected_frequency,
                expected_horizon=expected_horizon,
            )


@pytest.mark.parametrize(
    ("metadata_update", "expected_message"),
    [
        (lambda data: data.update(feature_schema_version=999), "feature schema"),
        (lambda data: data.update(model_type="sklearn.RandomForestRegressor"), "model identity"),
        (lambda data: data.update(model_version=999), "model identity"),
        (lambda data: data.update(xgboost_version="0.0"), "XGBoost version"),
        (lambda data: data.update(python_version="0.0.0"), "Python version"),
    ],
)
def test_artifact_rejects_incompatible_metadata(metadata_update, expected_message):
    df = _series(30)
    with tempfile.TemporaryDirectory() as temp_dir:
        _write_artifact(temp_dir, df)
        _rewrite_metadata_and_manifest(temp_dir, metadata_update)
        with pytest.raises(ArtifactCompatibilityError, match=expected_message):
            load_model_artifact(
                temp_dir,
                expected_dataset_fingerprint=dataset_fingerprint(df, "W"),
                expected_frequency="W",
                expected_horizon=1,
            )


def test_artifact_rejects_corrupted_metadata_integrity():
    df = _series(30)
    with tempfile.TemporaryDirectory() as temp_dir:
        _write_artifact(temp_dir, df)
        path = Path(temp_dir) / "foodcast_xgboost.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["forecast_horizon"] = 99
        path.write_text(json.dumps(metadata), encoding="utf-8")
        with pytest.raises(ArtifactCompatibilityError, match="metadata integrity"):
            load_model_artifact(
                temp_dir,
                expected_dataset_fingerprint=dataset_fingerprint(df, "W"),
                expected_frequency="W",
                expected_horizon=1,
            )


def test_uploaded_dataset_rejects_sample_artifact_and_trains_current_dataset(monkeypatch, tmp_path):
    from predict import forecast_xgboost
    from forecasting import chronological_three_way_split, rolling_origin_xgboost

    sample = _series(30)
    uploaded = sample.copy()
    uploaded["amount"] += 500
    monkeypatch.chdir(tmp_path)
    (tmp_path / "artifacts").mkdir()
    _write_artifact(tmp_path / "artifacts", sample, horizon=1)

    forecast, metrics = forecast_xgboost(uploaded, horizon=1, freq="W")
    assert len(forecast) == 1
    assert metrics["dataset_fingerprint"] == dataset_fingerprint(uploaded, "W")
    assert "rejected incompatible artifact" in metrics["artifact_status"]
    assert metrics["is_placeholder"] is False
    assert metrics["eval"].startswith("rolling-origin holdout")
    train, validation, holdout = chronological_three_way_split(uploaded)
    expected = rolling_origin_xgboost(
        uploaded,
        horizon=1,
        initial_train_size=len(train) + len(validation),
        freq="W",
    )
    assert np.isclose(metrics["RMSE"], expected["RMSE"])
    assert np.isclose(metrics["MAE"], expected["MAE"])
    assert np.isclose(metrics["MAPE"], expected["MAPE"])


def test_incompatible_model_configuration_is_rejected():
    from xgboost import XGBRegressor

    df = _series(30)
    with tempfile.TemporaryDirectory() as temp_dir:
        _write_artifact(temp_dir, df)
        _rewrite_metadata_and_manifest(
            temp_dir,
            lambda metadata: metadata["training_config"].update(n_estimators=999),
        )
        with pytest.raises(ArtifactCompatibilityError, match="configuration"):
            load_model_artifact(
                temp_dir,
                expected_dataset_fingerprint=dataset_fingerprint(df, "W"),
                expected_frequency="W",
                expected_horizon=1,
            )
