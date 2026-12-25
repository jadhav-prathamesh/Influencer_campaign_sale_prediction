"""Integration checks ensuring committed model.joblib and metrics.json stay in sync."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cleaner import CORE_FEATURES
from src.pipeline import (
    DEFAULT_MODEL_PATH,
    METRICS_PATH,
    load_metrics,
    load_model,
    predict_from_raw,
    raw_coefficients,
    raw_intercept,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_artifacts_exist_and_match_pipeline_parameters():
    assert DEFAULT_MODEL_PATH.exists(), "model.joblib is missing — run python train.py"
    assert METRICS_PATH.exists(), "metrics.json is missing — run python train.py"

    model = load_model()
    metrics = load_metrics()

    for key in (
        "cv_rmse",
        "cv_mae",
        "cv_r2",
        "alpha",
        "fold_metrics",
        "alpha_search",
        "model_benchmark",
        "residual_diagnostics",
        "feature_means",
        "imputer_medians",
        "training_ranges",
    ):
        assert key in metrics

    coefs = raw_coefficients(model)
    for feature in CORE_FEATURES:
        assert metrics["raw_coefficients"][feature] == pytest.approx(coefs[feature], rel=1e-9)

    assert metrics["intercept_raw_space"] == pytest.approx(raw_intercept(model), abs=1e-6)
    assert metrics["residual_diagnostics"]["imputed_rows_rmse"] > metrics["residual_diagnostics"]["clean_rows_rmse"]
    assert any(row["selected"] for row in metrics["model_benchmark"])


def test_saved_model_scores_sample_test_dataset_cleanly():
    test_path = ROOT_DIR / "messy_test_data.csv"
    assert test_path.exists()
    raw = pd.read_csv(test_path)
    preds = predict_from_raw(load_model(), raw)
    assert len(preds) == len(raw)
    assert np.isfinite(preds).all()
    assert (preds >= 0).all()
