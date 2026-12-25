import numpy as np
import pandas as pd
import pytest

from src.cleaner import (
    CORE_FEATURES,
    CampaignDataCleaner,
    MissingColumnsError,
    clean_campaign_dataframe,
)


def make_df(**overrides):
    row = {
        "Followers": 100_000.0,
        "EngagementRate (%)": 2.5,
        "AdSpend (GBP)": 5_000.0,
        "ContentQuality": 6.0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_strips_percent_sign():
    out = clean_campaign_dataframe(make_df(**{"EngagementRate (%)": "3.25%"}))
    assert out.loc[0, "EngagementRate (%)"] == pytest.approx(3.25)


def test_strips_pound_sign_and_commas():
    out = clean_campaign_dataframe(
        make_df(**{"AdSpend (GBP)": "£1,234.50", "Followers": "150,000"})
    )
    assert out.loc[0, "AdSpend (GBP)"] == pytest.approx(1234.5)
    assert out.loc[0, "Followers"] == pytest.approx(150_000.0)


def test_followers_in_thousands_are_scaled_up():
    out = clean_campaign_dataframe(
        pd.DataFrame(
            {
                "Followers": [20, 85, 174, 20_000, 200_000],
                "EngagementRate (%)": [2.0] * 5,
                "AdSpend (GBP)": [5_000.0] * 5,
                "ContentQuality": [5.0] * 5,
            }
        )
    )
    assert out["Followers"].tolist() == [20_000.0, 85_000.0, 174_000.0, 20_000.0, 200_000.0]


def test_negative_values_become_missing():
    out = clean_campaign_dataframe(
        make_df(
            **{
                "Followers": -5,
                "EngagementRate (%)": -2.5,
                "AdSpend (GBP)": "-£1,200",
                "ContentQuality": 0,
            }
        )
    )
    assert out[["Followers", "EngagementRate (%)", "AdSpend (GBP)", "ContentQuality"]].isna().all().all()


def test_extreme_outliers_become_missing():
    out = clean_campaign_dataframe(
        make_df(
            **{
                "Followers": 2_500_000_000,
                "EngagementRate (%)": 100.5,
                "AdSpend (GBP)": 10_000_000,
                "ContentQuality": 10.5,
            }
        )
    )
    assert out[CORE_FEATURES].isna().all().all()

    # Boundary values at the valid edges are kept.
    ok = clean_campaign_dataframe(
        make_df(
            **{
                "Followers": 1_000_000,
                "EngagementRate (%)": 100.0,
                "AdSpend (GBP)": 50_000,
                "ContentQuality": 10.0,
            }
        )
    )
    assert not ok[CORE_FEATURES].isna().any().any()


def test_missing_values_are_preserved_not_imputed():
    out = clean_campaign_dataframe(
        make_df(
            **{
                "Followers": np.nan,
                "EngagementRate (%)": None,
                "AdSpend (GBP)": "not a number",
                "ContentQuality": np.nan,
            }
        )
    )
    assert out[CORE_FEATURES].isna().all().all()


def test_unparseable_strings_become_missing():
    out = clean_campaign_dataframe(
        make_df(
            **{
                "Followers": "abc",
                "EngagementRate (%)": "N/A%",
                "AdSpend (GBP)": "£???",
                "ContentQuality": "high",
            }
        )
    )
    assert out[CORE_FEATURES].isna().all().all()


def test_metadata_columns_are_cleaned_when_present():
    df = make_df(
        ID=1,
        Timestamp="2026-12-15",
        Notes=None,
    )
    out = clean_campaign_dataframe(df)
    assert pd.api.types.is_datetime64_any_dtype(out["Timestamp"])
    assert out.loc[0, "Notes"] == "Missing"


def test_missing_required_column_raises_clear_error():
    df = make_df().drop(columns=["AdSpend (GBP)"])
    with pytest.raises(MissingColumnsError) as exc_info:
        clean_campaign_dataframe(df)
    assert "AdSpend (GBP)" in str(exc_info.value)
    assert exc_info.value.missing == ["AdSpend (GBP)"]
    for col in CORE_FEATURES:
        assert col in str(exc_info.value)


def test_multiple_missing_columns_are_all_named():
    df = pd.DataFrame({"Followers": [1000], "Notes": ["Good"]})
    with pytest.raises(MissingColumnsError) as exc_info:
        clean_campaign_dataframe(df)
    assert set(exc_info.value.missing) == {
        "EngagementRate (%)",
        "AdSpend (GBP)",
        "ContentQuality",
    }


def test_transformer_selects_core_features_and_ignores_metadata():
    df = pd.DataFrame(
        {
            "ID": [10],
            "Followers": ["85"],
            "EngagementRate (%)": ["3.2%"],
            "AdSpend (GBP)": ["£7,500"],
            "ContentQuality": [9.2],
            "Timestamp": ["2026-12-20"],
            "Notes": ["Good"],
            "Extra": ["ignored"],
        }
    )
    cleaner = CampaignDataCleaner()
    cleaned = cleaner.fit_transform(df)
    assert list(cleaned.columns) == CORE_FEATURES
    assert cleaned.loc[0, "Followers"] == pytest.approx(85_000.0)
    assert cleaned.loc[0, "EngagementRate (%)"] == pytest.approx(3.2)
    assert cleaned.loc[0, "AdSpend (GBP)"] == pytest.approx(7_500.0)
    assert cleaned.loc[0, "ContentQuality"] == pytest.approx(9.2)
    assert all(cleaned.dtypes == "float64")


def test_transformer_raises_on_missing_column():
    df = make_df().drop(columns=["EngagementRate (%)"])
    with pytest.raises(MissingColumnsError):
        CampaignDataCleaner().fit_transform(df)


def test_cleaner_does_not_mutate_input():
    df = make_df(**{"AdSpend (GBP)": "£1,000"})
    before = df.copy(deep=True)
    clean_campaign_dataframe(df)
    pd.testing.assert_frame_equal(df, before)


def test_followers_k_suffix_is_parsed_without_double_scaling():
    df = pd.DataFrame(
        {
            "Followers": ["85k", "120K", "1.5k", "0.5k", "1,500k", "badk"],
            "EngagementRate (%)": [2.0] * 6,
            "AdSpend (GBP)": [5_000.0] * 6,
            "ContentQuality": [5.0] * 6,
        }
    )
    out = clean_campaign_dataframe(df)["Followers"]
    assert out.iloc[0] == pytest.approx(85_000.0)
    assert out.iloc[1] == pytest.approx(120_000.0)
    assert out.iloc[2] == pytest.approx(1_500.0)
    assert out.iloc[3] == pytest.approx(500.0)
    assert pd.isna(out.iloc[4])  # 1,500,000 > FOLLOWERS_MAX
    assert pd.isna(out.iloc[5])
