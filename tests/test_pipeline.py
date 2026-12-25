import numpy as np
import pandas as pd
import pytest

from src.cleaner import CORE_FEATURES, MissingColumnsError, clean_campaign_dataframe
from src.pipeline import (
    batch_range_check,
    build_pipeline,
    check_input_ranges,
    feature_contributions,
    predict_from_raw,
    prediction_interval,
    raw_coefficients,
    raw_intercept,
)


def make_training_frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "Followers": rng.integers(20_000, 200_000, n).astype(float),
            "EngagementRate (%)": rng.uniform(0.5, 5.0, n),
            "AdSpend (GBP)": rng.uniform(1_000, 10_000, n),
            "ContentQuality": rng.uniform(1, 10, n),
        }
    )
    df["Sales (Units)"] = (
        5000
        + 0.05 * df["Followers"]
        + 500 * df["EngagementRate (%)"]
        + 0.8 * df["AdSpend (GBP)"]
        + 400 * df["ContentQuality"]
    )
    return df


@pytest.fixture(scope="module")
def fitted_pipeline():
    df = make_training_frame()
    return build_pipeline(alpha=1.0).fit(df, df["Sales (Units)"])


def test_pipeline_scores_messy_rows(fitted_pipeline):
    messy = pd.DataFrame(
        [
            {
                "Followers": "85",
                "EngagementRate (%)": "2.5%",
                "AdSpend (GBP)": "£1,200",
                "ContentQuality": 7.0,
            },
            {
                "Followers": 150_000,
                "EngagementRate (%)": 3.0,
                "AdSpend (GBP)": "£5,000",
                "ContentQuality": 5.0,
            },
            {
                "Followers": np.nan,
                "EngagementRate (%)": -1.0,
                "AdSpend (GBP)": 2_500_000,
                "ContentQuality": np.nan,
            },
        ]
    )
    preds = predict_from_raw(fitted_pipeline, messy)
    assert preds.shape == (3,)
    assert preds.dtype.kind == "i"
    assert (preds >= 0).all()


def test_pipeline_raises_for_missing_columns(fitted_pipeline):
    raw = make_training_frame(5).drop(columns=["ContentQuality"])
    with pytest.raises(MissingColumnsError) as exc_info:
        predict_from_raw(fitted_pipeline, raw)
    assert "ContentQuality" in str(exc_info.value)


def test_pipeline_ignores_extra_metadata_columns(fitted_pipeline):
    df = make_training_frame(3)
    raw = df[CORE_FEATURES].copy()
    raw["ID"] = [1, 2, 3]
    raw["Notes"] = ["Good", "Pending", "Review"]
    raw["Timestamp"] = ["2026-01-01", "2026-01-02", "2026-01-03"]
    assert np.array_equal(
        predict_from_raw(fitted_pipeline, raw), predict_from_raw(fitted_pipeline, df)
    )


def test_missing_and_invalid_values_are_imputed_with_training_medians(fitted_pipeline):
    medians = dict(
        zip(CORE_FEATURES, fitted_pipeline.named_steps["imputer"].statistics_)
    )
    with_median = pd.DataFrame([medians])
    with_missing = pd.DataFrame(
        [
            {
                "Followers": np.nan,
                "EngagementRate (%)": -3.0,
                "AdSpend (GBP)": "£999,999",
                "ContentQuality": 42.0,
            }
        ]
    )
    assert np.array_equal(
        predict_from_raw(fitted_pipeline, with_missing),
        predict_from_raw(fitted_pipeline, with_median),
    )


def test_raw_coefficients_invert_scaling(fitted_pipeline):
    model = fitted_pipeline.named_steps["model"]
    scaler = fitted_pipeline.named_steps["scaler"]
    raw = raw_coefficients(fitted_pipeline)
    assert set(raw) == set(CORE_FEATURES)
    for feature, coef, scale in zip(CORE_FEATURES, model.coef_, scaler.scale_):
        assert raw[feature] == pytest.approx(coef / scale)


def test_prediction_interval_is_clipped_at_zero():
    assert prediction_interval(10_000, 2_000) == (8_000, 12_000)
    assert prediction_interval(1_000, 2_000) == (0, 3_000)


def test_check_input_ranges_flags_only_outside_values():
    inside = {
        "Followers": 20_000,
        "EngagementRate (%)": 0.5,
        "AdSpend (GBP)": 1_000,
        "ContentQuality": 1.0,
    }
    assert check_input_ranges(inside) == []

    upper = {
        "Followers": 200_000,
        "EngagementRate (%)": 5.0,
        "AdSpend (GBP)": 10_000,
        "ContentQuality": 10.0,
    }
    assert check_input_ranges(upper) == []

    outside = {
        "Followers": 250_000,
        "EngagementRate (%)": 0.1,
        "AdSpend (GBP)": 500,
        "ContentQuality": 0.5,
    }
    warnings = check_input_ranges(outside)
    assert len(warnings) == 4
    joined = " ".join(warnings)
    for label in ["Followers", "Engagement rate", "Ad spend", "Content quality"]:
        assert label in joined


def test_batch_range_check_uses_cleaned_values():
    df = pd.DataFrame(
        [
            {
                "Followers": 100_000,
                "EngagementRate (%)": "2.5%",
                "AdSpend (GBP)": "£5,000",
                "ContentQuality": 6.0,
            },
            {
                "Followers": 100_000,
                "EngagementRate (%)": "2.5%",
                "AdSpend (GBP)": "£500",
                "ContentQuality": 6.0,
            },
            {
                "Followers": "85",
                "EngagementRate (%)": 2.5,
                "AdSpend (GBP)": 5_000,
                "ContentQuality": 6.0,
            },
        ]
    )
    outside, warnings = batch_range_check(df)
    assert outside.tolist() == [False, True, False]
    assert len(warnings) == 1
    assert "Ad spend" in warnings[0]
    assert "1 row(s) below" in warnings[0]

    cleaned = clean_campaign_dataframe(df)
    outside_precleaned, warnings_precleaned = batch_range_check(
        cleaned, already_cleaned=True
    )
    assert outside_precleaned.tolist() == outside.tolist()
    assert warnings_precleaned == warnings


def test_raw_intercept_reconstructs_pipeline_prediction_on_skewed_data():
    df = pd.DataFrame(
        {
            "Followers": [20_000.0] * 8 + [200_000.0] * 2,
            "EngagementRate (%)": [1.0, 1.2, 1.1, 1.3, 1.0, 1.5, 1.2, 1.4, 4.8, 5.0],
            "AdSpend (GBP)": [1_000.0] * 7 + [2_000.0, 8_000.0, 10_000.0],
            "ContentQuality": [2.0] * 8 + [9.0, 10.0],
        }
    )
    y = (
        1000
        + 0.05 * df["Followers"]
        + 200 * df["EngagementRate (%)"]
        + 0.8 * df["AdSpend (GBP)"]
        + 150 * df["ContentQuality"]
    )
    pipe = build_pipeline(alpha=0.1).fit(df, y)
    coefs = raw_coefficients(pipe)
    intercept = raw_intercept(pipe)

    sample = df.iloc[[0, 9]]
    expected = pipe.predict(sample)
    manual = intercept + sum(coefs[f] * sample[f].to_numpy() for f in CORE_FEATURES)
    assert manual == pytest.approx(expected, abs=1e-6)


def test_check_input_ranges_accepts_custom_ranges():
    custom_ranges = {
        "Followers": (50_000.0, 100_000.0),
        "EngagementRate (%)": (1.0, 3.0),
        "AdSpend (GBP)": (2_000.0, 6_000.0),
        "ContentQuality": (3.0, 8.0),
    }
    values = {
        "Followers": 40_000.0,
        "EngagementRate (%)": 2.0,
        "AdSpend (GBP)": 5_000.0,
        "ContentQuality": 5.0,
    }
    warnings = check_input_ranges(values, ranges=custom_ranges)
    assert len(warnings) == 1
    assert "Followers" in warnings[0]
    assert "50,000" in warnings[0]


def test_feature_contributions_sum_exactly_to_prediction(fitted_pipeline):
    row = pd.DataFrame(
        [
            {
                "Followers": "140k",
                "EngagementRate (%)": "3.5%",
                "AdSpend (GBP)": "£7,200",
                "ContentQuality": 8.0,
            }
        ]
    )
    decomp = feature_contributions(fitted_pipeline, row)
    expected_raw = float(fitted_pipeline.predict(row)[0])
    reconstructed = decomp["baseline"] + sum(decomp["contributions"].values())
    assert set(decomp["contributions"]) == set(CORE_FEATURES)
    assert reconstructed == pytest.approx(expected_raw, abs=1e-6)
    assert decomp["raw_prediction"] == pytest.approx(expected_raw, abs=1e-6)
    assert decomp["prediction"] == int(predict_from_raw(fitted_pipeline, row)[0])


def test_feature_contributions_rejects_multi_row_input(fitted_pipeline):
    df = make_training_frame(2)
    with pytest.raises(ValueError, match="single-row"):
        feature_contributions(fitted_pipeline, df)
