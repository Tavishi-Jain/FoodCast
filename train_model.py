"""Independent training and evaluation entry point for FoodCast."""

from __future__ import annotations

import argparse
import json

import pandas as pd
from xgboost import XGBRegressor

from forecasting import (
    aggregate_donations,
    artifact_metadata,
    build_causal_features,
    chronological_three_way_split,
    rolling_origin_naive,
    rolling_origin_xgboost,
    save_model_artifact,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the FoodCast XGBoost model")
    parser.add_argument("--data", default="data/sample_donations.csv")
    parser.add_argument("--freq", choices=["W", "2W", "ME"], default="W")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--artifact-dir", default="artifacts")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.horizon < 1:
        raise ValueError("Forecast horizon must be at least 1")

    source = pd.read_csv(args.data, parse_dates=["date"])
    periodic = aggregate_donations(source, args.freq)
    train, validation, holdout = chronological_three_way_split(periodic)

    validation_origin = len(train)
    naive_validation = rolling_origin_naive(
        pd.concat([train, validation], ignore_index=True),
        horizon=args.horizon,
        initial_train_size=validation_origin,
    )
    xgb_validation = rolling_origin_xgboost(
        pd.concat([train, validation], ignore_index=True),
        horizon=args.horizon,
        initial_train_size=validation_origin,
        freq=args.freq,
    )

    development = pd.concat([train, validation], ignore_index=True)
    holdout_origin = len(development)
    naive_holdout = rolling_origin_naive(
        periodic,
        horizon=args.horizon,
        initial_train_size=holdout_origin,
    )
    xgb_holdout = rolling_origin_xgboost(
        periodic,
        horizon=args.horizon,
        initial_train_size=holdout_origin,
        freq=args.freq,
    )

    X, y = build_causal_features(development["amount"], development["date"])
    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.08,
        max_depth=3,
        subsample=0.8,
        random_state=42,
        verbosity=0,
    )
    model.fit(X, y)

    metadata = artifact_metadata(
        model,
        source_df=source,
        frequency=args.freq,
        horizon=args.horizon,
        training_date_range=[
            development["date"].min().isoformat(),
            development["date"].max().isoformat(),
        ],
        split={
            "train": {
                "count": len(train),
                "start": train["date"].min().isoformat(),
                "end": train["date"].max().isoformat(),
            },
            "validation": {
                "count": len(validation),
                "start": validation["date"].min().isoformat(),
                "end": validation["date"].max().isoformat(),
            },
            "holdout": {
                "count": len(holdout),
                "start": holdout["date"].min().isoformat(),
                "end": holdout["date"].max().isoformat(),
            },
        },
        evaluation={
            "method": "rolling-origin",
            "frequency": args.freq,
            "horizon": args.horizon,
            "fold_policy": "expanding_window;recursive_predictions;identical_origins_and_targets",
            "validation_naive": naive_validation,
            "validation_xgboost": xgb_validation,
            "holdout_naive": naive_holdout,
            "holdout_xgboost": xgb_holdout,
            "holdout_not_used_for_model_selection": True,
        },
    )
    model_path, metadata_path = save_model_artifact(model, metadata, args.artifact_dir)

    print(json.dumps({
        "data_rows": len(periodic),
        "split": metadata["split"],
        "validation_naive": naive_validation,
        "validation_xgboost": xgb_validation,
        "holdout_naive": naive_holdout,
        "holdout_xgboost": xgb_holdout,
        "model_artifact": model_path,
        "metadata": metadata_path,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
