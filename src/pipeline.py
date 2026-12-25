"""Shared model pipeline, prediction helpers and guard rails."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cleaner import (
    CORE_FEATURES,
    TARGET,
    CampaignDataCleaner,
    clean_campaign_dataframe,
    validate_required_columns,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT_DIR / "model.joblib"
METRICS_PATH = ROOT_DIR / "metrics.json"

# Input ranges observed in the cleaned training data.
TRAINING_RANGES: dict[str, tuple[float, float]] = {
    "Followers": (20_000.0, 200_000.0),
    "EngagementRate (%)": (0.5, 5.0),
    "AdSpend (GBP)": (1_000.0, 10_000.0),
    "ContentQuality": (1.0, 10.0),
}

DISPLAY_NAMES: dict[str, str] = {
    "Followers": "Followers",
    "EngagementRate (%)": "Engagement rate (%)",
    "AdSpend (GBP)": "Ad spend (£)",
    "ContentQuality": "Content quality (1–10)",
}


def build_pipeline(alpha: float = 5.0) -> Pipeline:
    """Clean -> median impute -> standardise -> Ridge."""
    return Pipeline(
        steps=[
            ("cleaner", CampaignDataCleaner(features=CORE_FEATURES)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def load_model(path: Path | str = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the fitted pipeline saved by train.py."""
    return joblib.load(path)


def load_metrics(path: Path | str = METRICS_PATH) -> dict:
    """Load the metrics saved by train.py."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def raw_coefficients(pipeline: Pipeline) -> dict[str, float]:
    """Convert standardized Ridge coefficients back to raw input units."""
    model = pipeline.named_steps["model"]
    scaler = pipeline.named_steps["scaler"]
    return {
        feature: float(coef / scale)
        for feature, coef, scale in zip(CORE_FEATURES, model.coef_, scaler.scale_)
    }


def raw_intercept(pipeline: Pipeline) -> float:
    """Convert the standardized Ridge intercept back to raw input units."""
    model = pipeline.named_steps["model"]
    scaler = pipeline.named_steps["scaler"]
    coefs = raw_coefficients(pipeline)
    return float(
        model.intercept_
        - sum(
            coefs[feature] * mean
            for feature, mean in zip(CORE_FEATURES, scaler.mean_)
        )
    )


def feature_contributions(pipeline: Pipeline, raw_df: pd.DataFrame) -> dict:
    """Decompose a single-row prediction into intercept + exact additive feature contributions.

    Because the pipeline ends with StandardScaler -> Ridge, the sum of the
    standardized intercept and every feature's contribution equals the raw
    (unrounded, unclipped) model prediction exactly.
    """
    validate_required_columns(raw_df)
    if len(raw_df) != 1:
        raise ValueError("feature_contributions expects a single-row DataFrame.")
    cleaned = pipeline.named_steps["cleaner"].transform(raw_df)
    imputed = pipeline.named_steps["imputer"].transform(cleaned)
    scaled = pipeline.named_steps["scaler"].transform(imputed)[0]
    model = pipeline.named_steps["model"]
    baseline = float(model.intercept_)
    contributions = {
        feature: float(coef * z_val)
        for feature, coef, z_val in zip(CORE_FEATURES, model.coef_, scaled)
    }
    raw_prediction = float(baseline + sum(contributions.values()))
    return {
        "baseline": baseline,
        "contributions": contributions,
        "raw_prediction": raw_prediction,
        "prediction": int(max(0, round(raw_prediction))),
    }


def predict_from_raw(pipeline: Pipeline, raw_df: pd.DataFrame) -> np.ndarray:
    """Predict sales units from raw (messy) campaign rows."""
    validate_required_columns(raw_df)
    predictions = pipeline.predict(raw_df)
    return np.clip(np.round(predictions), 0, None).astype(int)


def prediction_interval(prediction: float, half_width: float) -> tuple[int, int]:
    """Symmetric prediction interval clipped at zero units."""
    low = max(0, int(round(prediction - half_width)))
    high = int(round(prediction + half_width))
    return low, high


def format_feature_value(feature: str, value: float) -> str:
    if feature == "Followers":
        return f"{value:,.0f}"
    if feature == "EngagementRate (%)":
        return f"{value:.1f}%"
    if feature == "AdSpend (GBP)":
        return f"£{value:,.0f}"
    return f"{value:.1f}"


def check_input_ranges(
    values: Mapping[str, float],
    ranges: Mapping[str, tuple[float, float]] | None = None,
) -> list[str]:
    """Return human-readable warnings for single inputs outside training ranges."""
    active_ranges = TRAINING_RANGES if ranges is None else ranges
    warnings: list[str] = []
    for feature, (low, high) in active_ranges.items():
        value = values.get(feature)
        if value is None or pd.isna(value):
            continue
        label = DISPLAY_NAMES[feature]
        shown = format_feature_value(feature, float(value))
        if value < low:
            warnings.append(
                f"{label} = {shown} is below the training range "
                f"({format_feature_value(feature, low)}–{format_feature_value(feature, high)}). "
                "The prediction is an extrapolation."
            )
        elif value > high:
            warnings.append(
                f"{label} = {shown} is above the training range "
                f"({format_feature_value(feature, low)}–{format_feature_value(feature, high)}). "
                "The prediction is an extrapolation."
            )
    return warnings


def batch_range_check(
    df: pd.DataFrame,
    *,
    already_cleaned: bool = False,
    ranges: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[pd.Series, list[str]]:
    """Flag rows outside training ranges after cleaning.

    Returns a boolean Series aligned to df.index and per-feature warnings.
    """
    cleaned = df if already_cleaned else clean_campaign_dataframe(df)
    active_ranges = TRAINING_RANGES if ranges is None else ranges
    any_outside = pd.Series(False, index=df.index)
    warnings: list[str] = []

    for feature, (low, high) in active_ranges.items():
        values = cleaned[feature]
        below = values < low
        above = values > high
        any_outside = any_outside | (below | above).fillna(False)
        n_below = int(below.fillna(False).sum())
        n_above = int(above.fillna(False).sum())
        if not (n_below or n_above):
            continue
        parts = []
        if n_below:
            parts.append(f"{n_below:,} row(s) below {format_feature_value(feature, low)}")
        if n_above:
            parts.append(f"{n_above:,} row(s) above {format_feature_value(feature, high)}")
        warnings.append(
            f"{DISPLAY_NAMES[feature]}: " + " and ".join(parts) + "."
        )

    return any_outside.astype(bool), warnings


# Re-exported for convenience when importing from src.pipeline
__all__ = [
    "CORE_FEATURES",
    "TARGET",
    "DEFAULT_MODEL_PATH",
    "METRICS_PATH",
    "TRAINING_RANGES",
    "DISPLAY_NAMES",
    "build_pipeline",
    "load_model",
    "load_metrics",
    "raw_coefficients",
    "raw_intercept",
    "feature_contributions",
    "predict_from_raw",
    "prediction_interval",
    "check_input_ranges",
    "batch_range_check",
]
