"""Train the Ridge sales model, tune alpha with 5-fold CV, and save artifacts.

Outputs (in the project root):
    model.joblib   fitted scikit-learn pipeline (cleaner -> imputer -> scaler -> Ridge)
    metrics.json   CV metrics, tuned alpha, coefficients and training metadata
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, KFold, cross_validate

from src.cleaner import CORE_FEATURES, TARGET, clean_campaign_dataframe
from src.pipeline import (
    DEFAULT_MODEL_PATH,
    METRICS_PATH,
    TRAINING_RANGES,
    build_pipeline,
    raw_coefficients,
)

ROOT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = ROOT_DIR / "messy_train_data.csv"
RANDOM_STATE = 42
CV_FOLDS = 5
ALPHA_GRID = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]


def main() -> None:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}")

    train_raw = pd.read_csv(TRAIN_PATH)
    missing_columns = [col for col in CORE_FEATURES + [TARGET] if col not in train_raw.columns]
    if missing_columns:
        raise ValueError(f"Training CSV is missing required columns: {missing_columns}")

    X = train_raw.drop(columns=[TARGET])
    y = pd.to_numeric(train_raw[TARGET], errors="coerce").astype("float64")
    if y.isna().any():
        raise ValueError(f"{TARGET} contains missing or non-numeric values; fix the training data.")
    if len(X) < CV_FOLDS:
        raise ValueError("Not enough rows for 5-fold cross-validation.")

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid={"model__alpha": ALPHA_GRID},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    best_alpha = float(search.best_params_["model__alpha"])
    pipeline = search.best_estimator_

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        n_jobs=-1,
    )

    fold_metrics = [
        {
            "fold": int(i + 1),
            "rmse": float(-scores["test_rmse"][i]),
            "mae": float(-scores["test_mae"][i]),
            "r2": float(scores["test_r2"][i]),
        }
        for i in range(CV_FOLDS)
    ]

    cv_results = search.cv_results_
    alpha_search = sorted(
        (
            {
                "alpha": float(alpha),
                "cv_rmse": float(-mean_score),
                "cv_rmse_std": float(std_score),
            }
            for alpha, mean_score, std_score in zip(
                cv_results["param_model__alpha"],
                cv_results["mean_test_score"],
                cv_results["std_test_score"],
            )
        ),
        key=lambda row: row["cv_rmse"],
    )

    model = pipeline.named_steps["model"]
    scaler = pipeline.named_steps["scaler"]
    imputer = pipeline.named_steps["imputer"]

    std_coefs = {
        feature: float(coef)
        for feature, coef in zip(CORE_FEATURES, model.coef_)
    }
    raw_coefs = raw_coefficients(pipeline)
    total_abs = float(sum(abs(value) for value in std_coefs.values()))
    relative_importance = {
        feature: float(abs(value) / total_abs * 100.0) if total_abs else 0.0
        for feature, value in std_coefs.items()
    }
    imputer_medians = {
        feature: float(value)
        for feature, value in zip(CORE_FEATURES, imputer.statistics_)
    }
    raw_intercept = float(
        model.intercept_
        - sum(raw_coefs[f] * imputer_medians[f] for f in CORE_FEATURES)
    )

    cleaned_train = clean_campaign_dataframe(train_raw)
    cleaned_missing = {
        feature: int(cleaned_train[feature].isna().sum()) for feature in CORE_FEATURES
    }

    metrics = {
        "target": TARGET,
        "features": list(CORE_FEATURES),
        "model_type": "Ridge regression",
        "alpha": best_alpha,
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "train_rows": int(len(train_raw)),
        "cv_rmse": float(-scores["test_rmse"].mean()),
        "cv_rmse_std": float(scores["test_rmse"].std()),
        "cv_mae": float(-scores["test_mae"].mean()),
        "cv_mae_std": float(scores["test_mae"].std()),
        "cv_r2": float(scores["test_r2"].mean()),
        "cv_r2_std": float(scores["test_r2"].std()),
        "fold_metrics": fold_metrics,
        "alpha_search": alpha_search,
        "standardized_coefficients": std_coefs,
        "raw_coefficients": raw_coefs,
        "relative_importance_pct": relative_importance,
        "intercept_standardized_space": float(model.intercept_),
        "intercept_raw_space": raw_intercept,
        "imputer_medians": imputer_medians,
        "feature_scales": {
            feature: float(scale)
            for feature, scale in zip(CORE_FEATURES, scaler.scale_)
        },
        "training_ranges": {
            feature: [float(low), float(high)]
            for feature, (low, high) in TRAINING_RANGES.items()
        },
        "target_mean": float(y.mean()),
        "target_std": float(y.std()),
        "target_min": float(y.min()),
        "target_max": float(y.max()),
        "cleaned_missing_values_in_train": cleaned_missing,
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    joblib.dump(pipeline, DEFAULT_MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"Trained on {len(train_raw):,} rows with 5-fold CV")
    print(f"Best alpha            : {best_alpha}")
    print(
        f"CV RMSE               : {metrics['cv_rmse']:.2f} +/- {metrics['cv_rmse_std']:.2f} units"
    )
    print(f"CV MAE                : {metrics['cv_mae']:.2f} units")
    print(f"CV R2                 : {metrics['cv_r2']:.4f} +/- {metrics['cv_r2_std']:.4f}")
    print(f"Saved model           : {DEFAULT_MODEL_PATH.name}")
    print(f"Saved metrics         : {METRICS_PATH.name}")


if __name__ == "__main__":
    main()
