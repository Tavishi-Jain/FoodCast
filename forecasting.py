"""Leakage-aware time-series forecasting helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import platform
from typing import Iterable

import numpy as np
import pandas as pd


CAUSAL_FEATURE_NAMES = ["t", "lag1", "lag4", "roll4", "roll12", "month", "quarter", "festival"]
FEATURE_SCHEMA_VERSION = 1
MODEL_TYPE = "xgboost.sklearn.XGBRegressor"
MODEL_VERSION = 1
AGGREGATION_POLICY = "positive_amounts;sort_date;keep_last_duplicate_date;sum_by_period;missing_periods_rejected"


@dataclass(frozen=True)
class ForecastResult:
    forecast: pd.DataFrame
    metrics: dict


def validate_donation_data(df: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "amount"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if len(df) < 10:
        raise ValueError("Need at least 10 valid observations for forecasting")

    clean = df.copy()
    if "observation_missing" in clean.columns:
        missing_period_count = int(clean["observation_missing"].fillna(False).sum())
        if missing_period_count:
            raise ValueError(
                f"Data has {missing_period_count} missing time periods; gap-filled or "
                "imputed values are not silently interpreted as zero donations"
            )
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
    clean["amount"] = pd.to_numeric(clean["amount"], errors="coerce")
    clean = clean.dropna(subset=["date", "amount"])
    clean = clean.loc[clean["amount"] > 0]
    clean = clean.sort_values("date").drop_duplicates("date", keep="last")
    if len(clean) < 10:
        raise ValueError("Need at least 10 valid, unique, chronological observations")
    return clean.reset_index(drop=True)


def aggregate_donations(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    clean = validate_donation_data(df)
    rule = {"W": "W-SUN", "2W": "2W-SUN", "ME": "ME", "M": "ME"}.get(freq, freq)
    aggregate = {"amount": "sum"}
    if "donors" in clean.columns:
        aggregate["donors"] = "sum"
    source_dates = set(clean.set_index("date").index.to_period(rule).unique())
    series = clean.set_index("date").resample(rule).agg(aggregate)
    periods = series.index.to_period(rule)
    missing_mask = ~periods.isin(source_dates)
    series["observation_missing"] = missing_mask
    series.loc[missing_mask, "amount"] = np.nan
    return series.reset_index()


def dataset_fingerprint(df: pd.DataFrame, freq: str) -> str:
    clean = validate_donation_data(df)
    periodic = aggregate_donations(clean, freq)
    canonical = {
        "frequency": freq,
        "aggregation_policy": AGGREGATION_POLICY,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "observations": [
            [pd.Timestamp(row.date).isoformat(), format(float(row.amount), ".17g")]
            for row in periodic[["date", "amount"]].itertuples(index=False)
        ],
    }
    encoded = json.dumps(canonical, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ArtifactCompatibilityError(ValueError):
    """Raised when an artifact cannot safely serve the current dataset/runtime."""


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = validate_donation_data(df)
    test_size = max(1, int(round(len(clean) * test_fraction)))
    if len(clean) - test_size < 10:
        test_size = len(clean) - 10
    if test_size < 1:
        raise ValueError("Dataset is too small for a chronological train/test split")
    return clean.iloc[:-test_size].copy(), clean.iloc[-test_size:].copy()


def chronological_three_way_split(
    df: pd.DataFrame,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean = validate_donation_data(df)
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("Training and validation fractions must sum to less than 1")
    train_size = max(10, int(round(len(clean) * train_fraction)))
    validation_size = max(1, int(round(len(clean) * validation_fraction)))
    holdout_size = len(clean) - train_size - validation_size
    if holdout_size < 1:
        raise ValueError("Dataset is too small for training, validation, and holdout")
    train = clean.iloc[:train_size].copy()
    validation = clean.iloc[train_size:train_size + validation_size].copy()
    holdout = clean.iloc[train_size + validation_size:].copy()
    return train, validation, holdout


def naive_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    if train.empty:
        raise ValueError("Cannot forecast from an empty training series")
    return np.repeat(float(train.iloc[-1]), horizon)


def build_causal_feature_row(
    history_amounts: list[float] | np.ndarray | pd.Series,
    forecast_date: pd.Timestamp,
    origin_time: int | None = None,
) -> pd.DataFrame:
    history = np.asarray(list(history_amounts), dtype=float)
    if len(history) < 4:
        raise ValueError("At least 4 historical observations are required for causal features")
    t = len(history) if origin_time is None else origin_time
    row = {
        "t": float(t),
        "lag1": float(history[-1]),
        "lag4": float(history[-4]),
        "roll4": float(np.mean(history[-4:])),
        "roll12": float(np.mean(history[-12:])),
        "month": float(pd.Timestamp(forecast_date).month),
        "quarter": float((pd.Timestamp(forecast_date).month - 1) // 3 + 1),
        "festival": float(pd.Timestamp(forecast_date).month in [10, 11, 12, 3]),
    }
    return pd.DataFrame([[row[name] for name in CAUSAL_FEATURE_NAMES]], columns=CAUSAL_FEATURE_NAMES)


def build_causal_features(
    amounts: pd.Series,
    dates: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    values = amounts.reset_index(drop=True)
    if dates is None:
        dates = pd.Series(pd.date_range("2000-01-01", periods=len(values), freq="W-SUN"))
    else:
        dates = dates.reset_index(drop=True)
    frame = pd.DataFrame({"amount": values, "date": dates})
    frame["t"] = np.arange(len(frame))
    rows = []
    targets = []
    for i in range(4, len(frame)):
        history = frame["amount"].iloc[:i].to_numpy(dtype=float)
        row = build_causal_feature_row(history, frame["date"].iloc[i], origin_time=int(frame["t"].iloc[i]))
        rows.append(row.iloc[0].to_dict())
        targets.append(float(frame["amount"].iloc[i]))
    if not rows:
        return pd.DataFrame(columns=CAUSAL_FEATURE_NAMES), pd.Series(dtype=float)
    features = pd.DataFrame(rows, columns=CAUSAL_FEATURE_NAMES)
    target = pd.Series(targets, dtype=float)
    return features, target


def forecast_metrics(actual: Iterable[float], predicted: Iterable[float]) -> dict:
    actual_array = np.asarray(list(actual), dtype=float)
    predicted_array = np.asarray(list(predicted), dtype=float)
    if actual_array.size == 0:
        raise ValueError("Cannot calculate metrics without observations")
    if actual_array.shape != predicted_array.shape:
        raise ValueError("Actual and predicted values must have the same shape")

    errors = actual_array - predicted_array
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    nonzero = np.abs(actual_array) > 1e-9
    mape = float(np.mean(np.abs(errors[nonzero] / actual_array[nonzero])) * 100) if nonzero.any() else None
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


def rolling_origin_forecasts(
    df: pd.DataFrame,
    horizon: int,
    initial_train_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    clean = validate_donation_data(df)
    values = clean["amount"].to_numpy(dtype=float)
    dates = clean["date"].to_numpy(dtype="datetime64[ns]")
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1")
    if initial_train_size < 10:
        raise ValueError("Initial training size must be at least 10")
    if len(values) - initial_train_size < horizon:
        raise ValueError("Not enough observations for the requested horizon")

    predictions = []
    actuals = []
    for origin in range(initial_train_size, len(values) - horizon + 1):
        history = values[:origin]
        actual = values[origin:origin + horizon]
        for step in range(horizon):
            predictions.append(float(history[-1]))
            actuals.append(float(actual[step]))
    return np.asarray(actuals, dtype=float), np.asarray(predictions, dtype=float)


def rolling_origin_xgboost(
    df: pd.DataFrame,
    horizon: int,
    initial_train_size: int,
    freq: str = "W",
) -> dict:
    from xgboost import XGBRegressor

    clean = validate_donation_data(df)
    values = clean["amount"].to_numpy(dtype=float)
    dates = clean["date"].to_numpy(dtype="datetime64[ns]")
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1")
    if initial_train_size < 10:
        raise ValueError("Initial training size must be at least 10")
    if len(values) - initial_train_size < horizon:
        raise ValueError("Not enough observations for the requested horizon")

    predictions = []
    actuals = []
    for origin in range(initial_train_size, len(values) - horizon + 1):
        history_values = values[:origin].copy()
        history_dates = pd.DatetimeIndex(dates[:origin])
        X_train, y_train = build_causal_features(
            pd.Series(history_values),
            pd.Series(history_dates),
        )
        if len(X_train) == 0:
            raise ValueError("Initial training window is too small for causal features")

        model = XGBRegressor(
            n_estimators=100,
            learning_rate=0.08,
            max_depth=3,
            subsample=0.8,
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train, y_train)

        recursive_history = list(history_values.astype(float))
        last_time = len(recursive_history)
        for step in range(horizon):
            last_observed_date = pd.Timestamp(dates[origin - 1])
            if freq in ("ME", "M"):
                offset = pd.offsets.MonthEnd(step + 1)
            elif freq in ("2W", "2W-SUN"):
                offset = pd.offsets.Week(2) * (step + 1)
            else:
                offset = pd.offsets.Week(1) * (step + 1)
            forecast_date = last_observed_date + offset
            row = build_causal_feature_row(
                recursive_history,
                forecast_date,
                origin_time=last_time + step,
            )
            prediction = float(max(model.predict(row)[0], 0.0))
            predictions.append(prediction)
            actuals.append(float(values[origin + step]))
            recursive_history.append(prediction)

    return {
        **forecast_metrics(actuals, predictions),
        "fold_count": len(values) - initial_train_size - horizon + 1,
    }


def artifact_metadata(
    model,
    *,
    source_df: pd.DataFrame,
    frequency: str,
    horizon: int,
    training_date_range: list[str],
    split: dict,
    evaluation: dict,
) -> dict:
    import joblib
    import pandas
    import xgboost

    model_config = {
        key: value for key, value in model.get_params().items()
        if key in {"n_estimators", "learning_rate", "max_depth", "subsample", "random_state"}
    }
    return {
        "model_type": MODEL_TYPE,
        "model_version": MODEL_VERSION,
        "xgboost_version": xgboost.__version__,
        "joblib_version": joblib.__version__,
        "python_version": platform.python_version(),
        "pandas_version": pandas.__version__,
        "numpy_version": np.__version__,
        "dataset_fingerprint": dataset_fingerprint(source_df, frequency),
        "training_date_range": training_date_range,
        "frequency": frequency,
        "forecast_horizon": horizon,
        "feature_names": list(CAUSAL_FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "aggregation_policy": AGGREGATION_POLICY,
        "training_config": model_config,
        "split": split,
        "evaluation": evaluation,
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def save_model_artifact(model, metadata: dict, artifact_dir: str = "artifacts") -> tuple[str, str]:
    from pathlib import Path
    import joblib

    directory = Path(artifact_dir)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "foodcast_xgboost.joblib"
    metadata_path = directory / "foodcast_xgboost.json"
    manifest_path = directory / "foodcast_xgboost.manifest.json"
    if metadata.get("model_type") != MODEL_TYPE:
        raise ArtifactCompatibilityError("Refusing to save an artifact with an unknown model type")
    if metadata.get("feature_names") != CAUSAL_FEATURE_NAMES:
        raise ArtifactCompatibilityError("Refusing to save an artifact with incompatible features")

    joblib.dump(model, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    manifest = {
        "manifest_version": 1,
        "model_sha256": _sha256_file(model_path),
        "metadata_sha256": _sha256_file(metadata_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return str(model_path), str(metadata_path)


def load_model_artifact(
    artifact_dir: str = "artifacts",
    *,
    expected_dataset_fingerprint: str,
    expected_frequency: str,
    expected_horizon: int,
) -> tuple[object, dict]:
    from pathlib import Path
    import joblib
    import pandas
    import xgboost

    directory = Path(artifact_dir)
    model_path = directory / "foodcast_xgboost.joblib"
    metadata_path = directory / "foodcast_xgboost.json"
    manifest_path = directory / "foodcast_xgboost.manifest.json"
    if not model_path.exists() and not metadata_path.exists() and not manifest_path.exists():
        raise FileNotFoundError("No FoodCast model artifact is present")
    if not model_path.exists() or not metadata_path.exists() or not manifest_path.exists():
        raise ArtifactCompatibilityError("Artifact files or integrity manifest are incomplete")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactCompatibilityError("Artifact metadata or integrity manifest is invalid") from exc

    if manifest.get("manifest_version") != 1:
        raise ArtifactCompatibilityError("Unsupported artifact manifest version")
    if manifest.get("metadata_sha256") != _sha256_file(metadata_path):
        raise ArtifactCompatibilityError("Artifact metadata integrity check failed")
    if manifest.get("model_sha256") != _sha256_file(model_path):
        raise ArtifactCompatibilityError("Serialized model integrity check failed")

    required = {
        "model_type", "model_version", "xgboost_version", "joblib_version", "python_version",
        "pandas_version", "numpy_version",
        "dataset_fingerprint", "training_date_range", "frequency", "forecast_horizon",
        "feature_names", "feature_schema_version", "aggregation_policy", "training_config",
        "split", "evaluation", "training_timestamp_utc",
    }
    if not required.issubset(metadata):
        raise ArtifactCompatibilityError("Artifact metadata is incomplete")
    if metadata["model_type"] != MODEL_TYPE or metadata["model_version"] != MODEL_VERSION:
        raise ArtifactCompatibilityError("Artifact model identity is incompatible")
    if metadata["dataset_fingerprint"] != expected_dataset_fingerprint:
        raise ArtifactCompatibilityError("Artifact was trained for a different dataset")
    if metadata["frequency"] != expected_frequency:
        raise ArtifactCompatibilityError("Artifact aggregation frequency does not match")
    if metadata["forecast_horizon"] != expected_horizon:
        raise ArtifactCompatibilityError("Artifact forecast horizon does not match")
    if metadata["feature_names"] != CAUSAL_FEATURE_NAMES or metadata["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        raise ArtifactCompatibilityError("Artifact feature schema or ordering is incompatible")
    if metadata["aggregation_policy"] != AGGREGATION_POLICY:
        raise ArtifactCompatibilityError("Artifact preprocessing policy is incompatible")
    if metadata["xgboost_version"] != xgboost.__version__:
        raise ArtifactCompatibilityError("Artifact XGBoost version does not match the runtime")
    if metadata["joblib_version"] != joblib.__version__:
        raise ArtifactCompatibilityError("Artifact joblib version does not match the runtime")
    if metadata["python_version"] != platform.python_version():
        raise ArtifactCompatibilityError("Artifact Python version does not match the runtime")
    if metadata["pandas_version"] != pandas.__version__ or metadata["numpy_version"] != np.__version__:
        raise ArtifactCompatibilityError("Artifact pandas/NumPy versions do not match the runtime")

    model = joblib.load(model_path)
    if (type(model).__module__ + "." + type(model).__name__) != MODEL_TYPE:
        raise ArtifactCompatibilityError("Serialized model type does not match artifact metadata")
    model_features = list(getattr(model, "feature_names_in_", []))
    if model_features != CAUSAL_FEATURE_NAMES:
        raise ArtifactCompatibilityError("Serialized model feature names or ordering are incompatible")
    serialized_config = {
        key: value for key, value in model.get_params().items()
        if key in {"n_estimators", "learning_rate", "max_depth", "subsample", "random_state"}
    }
    if serialized_config != metadata["training_config"]:
        raise ArtifactCompatibilityError("Serialized model configuration does not match its metadata")
    return model, metadata


def rolling_origin_naive(df: pd.DataFrame, horizon: int = 1, initial_train_size: int | None = None) -> dict:
    clean = validate_donation_data(df)
    values = clean["amount"].to_numpy(dtype=float)
    initial = initial_train_size or max(10, int(len(values) * 0.6))
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1")
    if len(values) - initial < 1:
        raise ValueError("Not enough observations for rolling-origin validation")

    predictions = []
    actuals = []
    for origin in range(initial, len(values) - horizon + 1):
        end = origin + horizon
        predictions.extend(np.repeat(values[origin - 1], horizon))
        actuals.extend(values[origin:end])
    actuals = np.asarray(actuals, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    return forecast_metrics(actuals, predictions)
