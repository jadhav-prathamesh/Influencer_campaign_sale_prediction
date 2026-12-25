"""Deterministic cleaning for messy influencer campaign data.

Imputation is deliberately left to the scikit-learn pipeline so that medians
are learned from training data only and no information leaks across folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CORE_FEATURES = [
    "Followers",
    "EngagementRate (%)",
    "AdSpend (GBP)",
    "ContentQuality",
]
TARGET = "Sales (Units)"

# Cleaning thresholds
FOLLOWERS_THOUSANDS_CEILING = 1_000.0
FOLLOWERS_MAX = 1_000_000.0
ENGAGEMENT_MAX = 100.0
AD_SPEND_MAX = 50_000.0
QUALITY_MIN = 1.0
QUALITY_MAX = 10.0


class MissingColumnsError(ValueError):
    """Raised when required campaign columns are absent from the input."""

    def __init__(self, missing: list[str], required: list[str] | None = None):
        self.missing = list(missing)
        self.required = list(required if required is not None else CORE_FEATURES)
        super().__init__(
            "Missing required column(s): "
            + ", ".join(f"'{col}'" for col in self.missing)
            + ". Required columns are: "
            + ", ".join(f"'{col}'" for col in self.required)
            + "."
        )


def validate_required_columns(
    df: pd.DataFrame, required: list[str] | None = None
) -> None:
    """Raise MissingColumnsError naming every absent required column."""
    required = list(required if required is not None else CORE_FEATURES)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise MissingColumnsError(missing, required)


def _to_numeric(series: pd.Series, strip: tuple[str, ...] = ()) -> pd.Series:
    """Convert a possibly messy column to float64, turning junk into NaN."""
    values = series.astype("string").str.strip()
    for token in strip:
        values = values.str.replace(token, "", regex=False)
    return pd.to_numeric(values, errors="coerce").astype("float64")


def _parse_followers(series: pd.Series) -> pd.Series:
    """Parse follower counts, supporting commas, trailing k/K, and values in thousands."""
    values = series.astype("string").str.strip().str.replace(",", "", regex=False)
    has_k_suffix = values.str.endswith(("k", "K"), na=False)
    stripped = values.where(~has_k_suffix, values.str[:-1].str.strip())
    numeric = pd.to_numeric(stripped, errors="coerce").astype("float64")
    # Explicit k/K suffix (e.g. "85k" -> 85,000); otherwise treat 0 < x < 1,000 as thousands.
    numeric = numeric.mask(has_k_suffix, numeric * 1_000.0)
    implicit_thousands = (~has_k_suffix) & (numeric > 0) & (numeric < FOLLOWERS_THOUSANDS_CEILING)
    numeric = numeric.mask(implicit_thousands, numeric * 1_000.0)
    return numeric.mask((numeric <= 0) | (numeric > FOLLOWERS_MAX))


def clean_campaign_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the four campaign features and any known metadata columns.

    Returns a copy with the same index. Invalid or impossible values become
    NaN so that a downstream imputer fitted on training data can fill them.
    """
    validate_required_columns(df)
    data = df.copy()

    data["Followers"] = _parse_followers(data["Followers"])

    engagement = _to_numeric(data["EngagementRate (%)"], strip=("%",))
    data["EngagementRate (%)"] = engagement.mask(
        (engagement < 0) | (engagement > ENGAGEMENT_MAX)
    )

    ad_spend = _to_numeric(data["AdSpend (GBP)"], strip=("£", ","))
    data["AdSpend (GBP)"] = ad_spend.mask(
        (ad_spend < 0) | (ad_spend > AD_SPEND_MAX)
    )

    quality = pd.to_numeric(data["ContentQuality"], errors="coerce").astype("float64")
    data["ContentQuality"] = quality.mask(
        (quality < QUALITY_MIN) | (quality > QUALITY_MAX)
    )

    if "Timestamp" in data.columns:
        data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce")
    if "Notes" in data.columns:
        data["Notes"] = data["Notes"].fillna("Missing").astype(str).str.strip()

    return data


class CampaignDataCleaner(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer that cleans raw campaign rows.

    - Selects the configured feature columns and ignores metadata/extras.
    - Strips '%', '£' and ',' formatting.
    - Converts Followers recorded in thousands (< 1,000) to full counts.
    - Converts negatives and extreme/corrupted values to NaN for imputation.
    """

    def __init__(self, features: list[str] | None = None):
        self.features = features

    def _features(self) -> list[str]:
        return list(self.features) if self.features is not None else list(CORE_FEATURES)

    def fit(self, X: pd.DataFrame, y=None) -> "CampaignDataCleaner":
        validate_required_columns(X)
        validate_required_columns(X, self._features())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        features = self._features()
        validate_required_columns(X, features)
        cleaned = clean_campaign_dataframe(X)
        return cleaned[features].astype("float64").reset_index(drop=True)
