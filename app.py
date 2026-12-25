"""Streamlit dashboard: score influencer campaigns and inspect the Ridge model."""

from __future__ import annotations

import io
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.cleaner import (
    CORE_FEATURES,
    FOLLOWERS_THOUSANDS_CEILING,
    TARGET,
    MissingColumnsError,
    clean_campaign_dataframe,
    validate_required_columns,
)
from src.pipeline import (
    DISPLAY_NAMES,
    batch_range_check,
    check_input_ranges,
    format_feature_value,
    load_metrics,
    load_model,
    predict_from_raw,
    prediction_interval,
)

ROOT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = ROOT_DIR / "messy_train_data.csv"

# Vercel-inspired chart palette (pairs with .streamlit/config.toml).
BLUE = "#3291ff"
CYAN = "#50e3c2"
TEXT = "#ededed"
MUTED = "#a1a1aa"
GRID = "#1f1f1f"
BORDER = "#262626"
AMBER = "#f5a623"

CHART_LABELS = {
    "Followers": "Followers",
    "EngagementRate (%)": "Engagement rate",
    "AdSpend (GBP)": "Ad spend",
    "ContentQuality": "Content quality",
}

SCENARIOS = {
    "Followers": ("+10,000 followers", 10_000.0),
    "EngagementRate (%)": ("+1.0 percentage point", 1.0),
    "AdSpend (GBP)": ("+£1,000 ad spend", 1_000.0),
    "ContentQuality": ("+1.0 quality point", 1.0),
}

st.set_page_config(
    page_title="Influencer campaign sales predictor",
    page_icon=":material/insights:",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    return load_metrics()


@st.cache_data(show_spinner=False, max_entries=1)
def get_training_scatter() -> pd.DataFrame:
    raw = pd.read_csv(TRAIN_PATH)
    predictions = predict_from_raw(get_model(), raw)
    frame = pd.DataFrame(
        {
            "Actual": raw[TARGET].astype(float),
            "Predicted": predictions.astype(float),
        }
    )
    if len(frame) > 1_200:
        frame = frame.sample(1_200, random_state=42)
    return frame.reset_index(drop=True)


@st.cache_data(show_spinner="Cleaning data and scoring campaigns...", max_entries=5)
def score_batch(file_bytes: bytes) -> dict:
    try:
        raw = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:  # malformed CSV, encoding issues, etc.
        return {"error": f"Could not read the CSV file: {exc}"}

    if raw.empty:
        return {"error": "The uploaded CSV contains no data rows."}

    try:
        validate_required_columns(raw)
    except MissingColumnsError as exc:
        return {
            "error": str(exc),
            "found": [str(col) for col in raw.columns],
        }

    model = get_model()
    metrics = get_metrics()
    rmse = float(metrics["cv_rmse"])
    active_ranges = {
        feature: (float(bounds[0]), float(bounds[1]))
        for feature, bounds in metrics["training_ranges"].items()
    }

    cleaned = clean_campaign_dataframe(raw)
    predictions = predict_from_raw(model, raw)
    low = np.maximum(0, np.round(predictions - rmse)).astype(int)
    high = np.round(predictions + rmse).astype(int)
    outside, range_warnings = batch_range_check(
        cleaned, already_cleaned=True, ranges=active_ranges
    )

    result = pd.DataFrame(index=raw.index)
    if "ID" in raw.columns:
        result["ID"] = raw["ID"]
    for feature in CORE_FEATURES:
        result[DISPLAY_NAMES[feature]] = cleaned[feature]
    result["Predicted sales (units)"] = predictions
    result["Approx. low (units)"] = low
    result["Approx. high (units)"] = high
    result["Outside training range"] = np.where(outside, "Yes", "No")
    for col in raw.columns:
        if col not in CORE_FEATURES and col != "ID" and col not in result.columns:
            result[col] = raw[col]

    imputed = {
        DISPLAY_NAMES[feature]: int(cleaned[feature].isna().sum())
        for feature in CORE_FEATURES
    }
    summary = pd.DataFrame(
        [
            {
                "Feature": DISPLAY_NAMES[feature],
                "Values imputed": int(cleaned[feature].isna().sum()),
                "Cleaned min": float(cleaned[feature].min()),
                "Cleaned median": float(cleaned[feature].median()),
                "Cleaned max": float(cleaned[feature].max()),
            }
            for feature in CORE_FEATURES
        ]
    )
    cleaned_preview = cleaned[CORE_FEATURES].rename(columns=DISPLAY_NAMES)

    return {
        "result": result,
        "summary": summary,
        "preview": cleaned_preview,
        "warnings": range_warnings,
        "rows": int(len(raw)),
        "outside_count": int(outside.sum()),
        "imputed": imputed,
    }


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------
def style_chart(chart):
    """Apply the Vercel-inspired chart theme."""
    return (
        chart.configure(background="transparent", font="Inter")
        .configure_view(strokeOpacity=0)
        .configure_axis(
            domainColor=BORDER,
            tickColor=BORDER,
            labelColor=MUTED,
            titleColor=MUTED,
            gridColor=GRID,
            gridOpacity=1,
            gridWidth=1,
            labelFontSize=11,
            titleFontSize=12,
            titleFontWeight=500,
            labelPadding=6,
            titlePadding=10,
        )
        .configure_legend(
            labelColor=MUTED,
            labelFontSize=11,
            titleColor=MUTED,
            orient="top",
            symbolStrokeWidth=0,
        )
        .configure_title(
            color=TEXT,
            fontSize=14,
            fontWeight=600,
            anchor="start",
            offset=14,
        )
        .configure_text(color=TEXT, font="Inter")
    )


def render_chart(chart, height: int = 280) -> None:
    st.altair_chart(style_chart(chart).properties(width="container", height=height), theme=None)


def build_sensitivity_data(
    model, base_inputs: dict, feature: str, grid: np.ndarray, rmse: float
) -> pd.DataFrame:
    rows = []
    for value in grid:
        row = dict(base_inputs)
        row[feature] = float(value)
        rows.append(row)
    predictions = predict_from_raw(model, pd.DataFrame(rows))
    return pd.DataFrame(
        {
            "x": np.asarray(grid, dtype=float),
            "Pred": predictions.astype(float),
            "Low": np.maximum(0.0, predictions - rmse),
            "High": predictions + rmse,
        }
    )


def build_sensitivity_chart(
    df: pd.DataFrame,
    current_x: float,
    current_y: float,
    color: str,
    x_title: str,
    show_current: bool,
):
    x_min, x_max = float(df["x"].min()), float(df["x"].max())
    y_low, y_high = float(df["Low"].min()), float(df["High"].max())
    pad = max((y_high - y_low) * 0.08, 200.0)
    x_scale = alt.Scale(domain=[x_min, x_max], nice=False)
    y_scale = alt.Scale(domain=[max(0.0, y_low - pad), y_high + pad], nice=False)

    x_axis = alt.Axis(
        title=x_title,
        format="~s",
        tickCount=6,
        grid=False,
        labelColor=MUTED,
        titleColor=MUTED,
        domainColor=BORDER,
        tickColor=BORDER,
    )
    y_axis = alt.Axis(
        title="Predicted sales (units)",
        format=",.0f",
        tickCount=4,
        grid=True,
        gridColor=GRID,
        labelColor=MUTED,
        titleColor=MUTED,
        domain=False,
        tickColor=BORDER,
    )

    base = alt.Chart(df).encode(x=alt.X("x:Q", scale=x_scale, axis=x_axis))
    band = base.mark_area(color=color, opacity=0.14, line=False).encode(
        y=alt.Y("Low:Q", scale=y_scale, axis=None),
        y2="High:Q",
    )
    line = base.mark_line(color=color, strokeWidth=2.5, interpolate="monotone").encode(
        y=alt.Y("Pred:Q", scale=y_scale, axis=y_axis),
    )
    hover = base.mark_circle(size=150, opacity=0.001).encode(
        y=alt.Y("Pred:Q", scale=y_scale, axis=None),
        tooltip=[
            alt.Tooltip(field="x", type="quantitative", title=x_title, format=",.0f"),
            alt.Tooltip(field="Pred", type="quantitative", title="Predicted sales", format=",.0f"),
            alt.Tooltip(field="Low", type="quantitative", title="Approx. low", format=",.0f"),
            alt.Tooltip(field="High", type="quantitative", title="Approx. high", format=",.0f"),
        ],
    )

    layers = [band, line, hover]
    if show_current:
        rule = (
            alt.Chart(pd.DataFrame({"x": [current_x]}))
            .mark_rule(color=TEXT, opacity=0.35, strokeDash=[4, 4])
            .encode(x=alt.X("x:Q", scale=x_scale))
        )
        marker = (
            alt.Chart(pd.DataFrame({"x": [current_x], "Pred": [current_y]}))
            .mark_circle(size=120, color=TEXT, stroke=color, strokeWidth=3)
            .encode(
                x=alt.X("x:Q", scale=x_scale),
                y=alt.Y("Pred:Q", scale=y_scale, axis=None),
                tooltip=[
                    alt.Tooltip(field="x", type="quantitative", title=x_title, format=",.0f"),
                    alt.Tooltip(field="Pred", type="quantitative", title="Predicted sales", format=",.0f"),
                ],
            )
        )
        layers.extend([rule, marker])

    return alt.layer(*layers).resolve_scale(x="shared", y="independent")


def build_fold_chart(fold_df: pd.DataFrame, mean_rmse: float):
    folds = [f"Fold {int(n)}" for n in fold_df["fold"]]
    data = fold_df.assign(Fold=folds)
    line = (
        alt.Chart(data)
        .mark_line(
            color=BLUE,
            strokeWidth=2.5,
            point=alt.OverlayMarkDef(
                color=BLUE, filled=True, size=90, stroke="#000000", strokeWidth=2
            ),
        )
        .encode(
            x=alt.X(
                "Fold:N",
                sort=folds,
                axis=alt.Axis(
                    title=None,
                    labelAngle=0,
                    labelColor=MUTED,
                    domainColor=BORDER,
                    tickColor=BORDER,
                    labelPadding=6,
                ),
            ),
            y=alt.Y(
                "rmse:Q",
                title="RMSE (units)",
                scale=alt.Scale(zero=False, nice=True),
                axis=alt.Axis(
                    format=",.0f",
                    tickCount=4,
                    gridColor=GRID,
                    labelColor=MUTED,
                    titleColor=MUTED,
                    domain=False,
                    tickColor=BORDER,
                ),
            ),
            tooltip=[
                alt.Tooltip(field="Fold", type="nominal", title="Fold"),
                alt.Tooltip(field="rmse", type="quantitative", title="RMSE", format=",.1f"),
                alt.Tooltip(field="r2", type="quantitative", title="R²", format=".3f"),
            ],
        )
    )
    mean_line = (
        alt.Chart(pd.DataFrame({"rmse": [mean_rmse]}))
        .mark_rule(color=CYAN, strokeDash=[4, 4], strokeWidth=1.5)
        .encode(y=alt.Y("rmse:Q"))
    )
    return alt.layer(line, mean_line).resolve_scale(y="shared")


def build_importance_chart(coef_df: pd.DataFrame):
    chart_df = pd.DataFrame(
        {
            "Feature": coef_df["Feature"].map(
                lambda name: next(
                    (CHART_LABELS[key] for key in CORE_FEATURES if DISPLAY_NAMES[key] == name),
                    name,
                )
            ),
            "Importance": coef_df["Relative importance (%)"].astype(float),
            "Coefficient": coef_df["Standardized coefficient (units per +1 SD)"].astype(float),
        }
    )
    max_importance = float(chart_df["Importance"].max())
    importance_scale = alt.Scale(domain=[0, max_importance * 1.3])
    bars = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=6, color=BLUE, size=26)
        .encode(
            y=alt.Y(
                "Feature:N",
                sort="-x",
                title=None,
                axis=alt.Axis(
                    labelColor=TEXT,
                    labelFontSize=12,
                    labelFontWeight=500,
                    grid=False,
                    domain=False,
                    tickSize=0,
                    labelLimit=200,
                    labelPadding=8,
                ),
            ),
            x=alt.X(
                "Importance:Q",
                title="Relative importance (%)",
                scale=importance_scale,
                axis=alt.Axis(
                    format=".0f",
                    tickCount=4,
                    gridColor=GRID,
                    labelColor=MUTED,
                    titleColor=MUTED,
                    domain=False,
                    tickColor=BORDER,
                ),
            ),
            tooltip=[
                alt.Tooltip(field="Feature", type="nominal", title="Feature"),
                alt.Tooltip(field="Importance", type="quantitative", title="Relative importance (%)", format=".1f"),
                alt.Tooltip(field="Coefficient", type="quantitative", title="Std. coefficient", format=",.1f"),
            ],
        )
    )
    labels = (
        alt.Chart(chart_df)
        .mark_text(align="left", dx=8, color=TEXT, fontSize=12, fontWeight=600)
        .encode(
            y=alt.Y("Feature:N", sort="-x", title=None),
            x=alt.X("Importance:Q", scale=importance_scale),
            text=alt.Text("Importance:Q", format=".1f"),
        )
    )
    return alt.layer(labels, bars).resolve_scale(x="shared", y="shared")


def build_scatter_chart(scatter_df: pd.DataFrame):
    lo = float(min(scatter_df["Actual"].min(), scatter_df["Predicted"].min()))
    hi = float(max(scatter_df["Actual"].max(), scatter_df["Predicted"].max()))
    x_scale = alt.Scale(domain=[lo, hi], nice=True)
    y_scale = alt.Scale(domain=[lo, hi], nice=True)
    points = (
        alt.Chart(scatter_df)
        .mark_circle(size=24, color=BLUE, opacity=0.35)
        .encode(
            x=alt.X(
                "Actual:Q",
                title="Actual sales (units)",
                scale=x_scale,
                axis=alt.Axis(
                    format="~s",
                    tickCount=4,
                    gridColor=GRID,
                    labelColor=MUTED,
                    titleColor=MUTED,
                    domain=False,
                    tickColor=BORDER,
                ),
            ),
            y=alt.Y(
                "Predicted:Q",
                title="Predicted sales (units)",
                scale=y_scale,
                axis=alt.Axis(
                    format="~s",
                    tickCount=4,
                    gridColor=GRID,
                    labelColor=MUTED,
                    titleColor=MUTED,
                    domain=False,
                    tickColor=BORDER,
                ),
            ),
            tooltip=[
                alt.Tooltip(field="Actual", type="quantitative", title="Actual sales", format=",.0f"),
                alt.Tooltip(field="Predicted", type="quantitative", title="Predicted sales", format=",.0f"),
            ],
        )
    )
    identity = (
        alt.Chart(pd.DataFrame({"Actual": [lo, hi], "Predicted": [lo, hi]}))
        .mark_line(color=CYAN, strokeDash=[5, 4], strokeWidth=1.5)
        .encode(
            x=alt.X("Actual:Q", scale=x_scale),
            y=alt.Y("Predicted:Q", scale=y_scale),
        )
    )
    return alt.layer(identity, points).resolve_scale(x="shared", y="shared")


def build_batch_histogram(result: pd.DataFrame):
    hist_df = pd.DataFrame({"Predicted": result["Predicted sales (units)"].astype(float)})
    return (
        alt.Chart(hist_df)
        .mark_bar(color=BLUE, cornerRadiusEnd=4, opacity=0.9)
        .encode(
            x=alt.X(
                "Predicted:Q",
                bin=alt.Bin(maxbins=30),
                title="Predicted sales (units)",
                axis=alt.Axis(
                    format="~s",
                    grid=False,
                    labelColor=MUTED,
                    titleColor=MUTED,
                    domainColor=BORDER,
                    tickColor=BORDER,
                ),
            ),
            y=alt.Y(
                "count():Q",
                title="Campaigns",
                axis=alt.Axis(
                    tickCount=4,
                    gridColor=GRID,
                    labelColor=MUTED,
                    titleColor=MUTED,
                    domain=False,
                    tickColor=BORDER,
                ),
            ),
            tooltip=[alt.Tooltip(field="count()", type="quantitative", title="Campaigns")],
        )
    )


def build_batch_scatter(result: pd.DataFrame):
    status = result["Outside training range"].map(
        {"Yes": "Outside range", "No": "Within range"}
    )
    scatter_df = pd.DataFrame(
        {
            "Spend": result["Ad spend (£)"].astype(float),
            "Followers": result["Followers"].astype(float),
            "Predicted": result["Predicted sales (units)"].astype(float),
            "Status": status,
        }
    ).dropna(subset=["Spend", "Predicted"])
    if len(scatter_df) > 1_500:
        scatter_df = scatter_df.sample(1_500, random_state=42)
    if scatter_df.empty:
        return None
    return (
        alt.Chart(scatter_df)
        .mark_circle(size=26, opacity=0.5)
        .encode(
            x=alt.X(
                "Spend:Q",
                title="Ad spend (£)",
                scale=alt.Scale(zero=False, nice=True),
                axis=alt.Axis(
                    format="~s",
                    tickCount=4,
                    gridColor=GRID,
                    labelColor=MUTED,
                    titleColor=MUTED,
                    domain=False,
                    tickColor=BORDER,
                ),
            ),
            y=alt.Y(
                "Predicted:Q",
                title="Predicted sales (units)",
                scale=alt.Scale(zero=False, nice=True),
                axis=alt.Axis(
                    format="~s",
                    tickCount=4,
                    gridColor=GRID,
                    labelColor=MUTED,
                    titleColor=MUTED,
                    domain=False,
                    tickColor=BORDER,
                ),
            ),
            color=alt.Color(
                "Status:N",
                title=None,
                scale=alt.Scale(
                    domain=["Within range", "Outside range"], range=[BLUE, AMBER]
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip(field="Spend", type="quantitative", title="Ad spend (£)", format=",.0f"),
                alt.Tooltip(field="Followers", type="quantitative", title="Followers", format=",.0f"),
                alt.Tooltip(field="Predicted", type="quantitative", title="Predicted sales", format=",.0f"),
                alt.Tooltip(field="Status", type="nominal", title="Training range"),
            ],
        )
    )


# ---------------------------------------------------------------------------
# Header and artifact loading
# ---------------------------------------------------------------------------
st.title("Influencer campaign sales predictor")
st.caption(
    "Estimate product units sold from follower reach, engagement, ad spend and content quality. "
    "Predictions come from a cross-validated Ridge regression pipeline."
)

try:
    model = get_model()
    metrics = get_metrics()
except Exception as exc:
    st.error(
        "Model artifacts could not be loaded. Train the model first to create "
        f"`model.joblib` and `metrics.json`. Details: {exc}"
    )
    st.code("python train.py")
    st.stop()

rmse = float(metrics["cv_rmse"])
training_ranges = metrics["training_ranges"]

with st.container(horizontal=True):
    st.badge(f"{metrics['model_type']}", icon=":material/auto_graph:", color="blue")
    st.badge(
        f"5-fold CV R² {metrics['cv_r2']:.3f}",
        icon=":material/verified:",
        color="green",
    )
    st.badge(f"±{rmse:,.0f} units typical error", icon=":material/straighten:", color="gray")

st.space("small")

tab_single, tab_batch, tab_insights = st.tabs(
    ["Single prediction", "Batch predictions", "Model insights"]
)

# ---------------------------------------------------------------------------
# Tab 1: Single prediction
# ---------------------------------------------------------------------------
with tab_single:
    with st.container(border=True):
        st.markdown("**Campaign inputs**")
        st.caption(
            "Adjust the four levers and the prediction updates instantly. "
            "Values outside the training ranges are flagged as extrapolations."
        )
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        with c1:
            followers = st.number_input(
                "Followers",
                min_value=0,
                max_value=10_000_000,
                value=100_000,
                step=1_000,
                help=(
                    "Total followers at campaign time. Values under 1,000 are "
                    "treated as recorded in thousands (e.g. 85 becomes 85,000)."
                ),
            )
        with c2:
            engagement = st.number_input(
                "Engagement rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=2.8,
                step=0.1,
                format="%.2f",
            )
        with c3:
            ad_spend = st.number_input(
                "Ad spend (£)",
                min_value=0.0,
                max_value=1_000_000.0,
                value=5_000.0,
                step=100.0,
                format="%.2f",
            )
        with c4:
            quality = st.number_input(
                "Content quality (1-10)",
                min_value=0.0,
                max_value=10.0,
                value=5.5,
                step=0.1,
                format="%.1f",
            )
        st.caption(
            "The same cleaning rules as batch uploads apply: invalid or extreme "
            "values are treated as missing and imputed with training medians."
        )

    raw_values = {
        "Followers": float(followers),
        "EngagementRate (%)": float(engagement),
        "AdSpend (GBP)": float(ad_spend),
        "ContentQuality": float(quality),
    }
    raw_single = pd.DataFrame([raw_values])
    cleaned_single = clean_campaign_dataframe(raw_single)
    prediction = int(predict_from_raw(model, raw_single)[0])
    low, high = prediction_interval(prediction, rmse)

    imputer_medians = metrics["imputer_medians"]
    cleaning_notes: list[str] = []
    if 0 < raw_values["Followers"] < FOLLOWERS_THOUSANDS_CEILING:
        cleaning_notes.append(
            f"Followers = {raw_values['Followers']:,.0f} was treated as recorded in thousands "
            f"({cleaned_single.loc[0, 'Followers']:,.0f})."
        )
    for feature in CORE_FEATURES:
        if pd.isna(cleaned_single.loc[0, feature]):
            cleaning_notes.append(
                f"{DISPLAY_NAMES[feature]} = {format_feature_value(feature, raw_values[feature])} "
                "is outside the valid cleaning bounds and was replaced with the training median "
                f"({format_feature_value(feature, float(imputer_medians[feature]))})."
            )

    cleaned_values = {
        feature: float(cleaned_single.loc[0, feature])
        for feature in CORE_FEATURES
        if pd.notna(cleaned_single.loc[0, feature])
    }
    active_ranges = {
        feature: (float(bounds[0]), float(bounds[1]))
        for feature, bounds in training_ranges.items()
    }
    range_warnings = check_input_ranges(cleaned_values, ranges=active_ranges)

    for message in cleaning_notes:
        st.info(message, icon=":material/info:")
    if range_warnings:
        for message in range_warnings:
            st.warning(message, icon=":material/warning:")

    res_left, res_right = st.columns(2, gap="medium")
    with res_left:
        with st.container(border=True):
            st.metric("Predicted sales", f"{prediction:,} units")
            if range_warnings:
                st.badge(
                    "Extrapolation",
                    icon=":material/warning:",
                    color="orange",
                )
            else:
                st.badge(
                    "Within training range",
                    icon=":material/check_circle:",
                    color="green",
                )
            st.caption("Point estimate from the tuned Ridge pipeline.")
    with res_right:
        with st.container(border=True):
            st.metric("Approximate range", f"{low:,} – {high:,} units")
            st.caption(
                f"Point estimate ± CV RMSE ({rmse:,.0f} units, read from "
                "`metrics.json`). This is an approximate 1-sigma band, not a guarantee."
            )

    st.space("small")
    st.markdown("#### Sales sensitivity")
    st.caption(
        "How predicted sales move as one input changes across the training range, "
        "holding the other inputs fixed. The shaded band is the approximate ±CV RMSE range."
    )

    effective_row = cleaned_single[CORE_FEATURES].fillna(
        pd.Series(imputer_medians)
    ).iloc[0]
    effective_inputs = {
        feature: float(effective_row[feature]) for feature in CORE_FEATURES
    }

    followers_lo, followers_hi = training_ranges["Followers"]
    spend_lo, spend_hi = training_ranges["AdSpend (GBP)"]
    followers_df = build_sensitivity_data(
        model,
        effective_inputs,
        "Followers",
        np.linspace(followers_lo, followers_hi, 31),
        rmse,
    )
    spend_df = build_sensitivity_data(
        model,
        effective_inputs,
        "AdSpend (GBP)",
        np.linspace(spend_lo, spend_hi, 31),
        rmse,
    )

    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        with st.container(border=True):
            st.markdown("**Followers response**")
            followers_in_range = followers_lo <= effective_inputs["Followers"] <= followers_hi
            render_chart(
                build_sensitivity_chart(
                    followers_df,
                    effective_inputs["Followers"],
                    prediction,
                    BLUE,
                    "Followers",
                    show_current=followers_in_range,
                ),
                height=250,
            )
            if followers_in_range:
                st.caption("White marker shows the current input; band is approximate ±CV RMSE.")
            else:
                st.caption(
                    "Current followers input is outside the training range shown; band is approximate ±CV RMSE."
                )
    with ch2:
        with st.container(border=True):
            st.markdown("**Ad spend response**")
            spend_in_range = spend_lo <= effective_inputs["AdSpend (GBP)"] <= spend_hi
            render_chart(
                build_sensitivity_chart(
                    spend_df,
                    effective_inputs["AdSpend (GBP)"],
                    prediction,
                    CYAN,
                    "Ad spend (£)",
                    show_current=spend_in_range,
                ),
                height=250,
            )
            if spend_in_range:
                st.caption("White marker shows the current input; band is approximate ±CV RMSE.")
            else:
                st.caption(
                    "Current ad spend input is outside the training range shown; band is approximate ±CV RMSE."
                )

# ---------------------------------------------------------------------------
# Tab 2: Batch predictions
# ---------------------------------------------------------------------------
with tab_batch:
    with st.container(border=True):
        st.markdown("**Score a messy CSV**")
        st.caption(
            "Required columns: `Followers`, `EngagementRate (%)`, `AdSpend (GBP)`, "
            "`ContentQuality`. Extra columns (including `ID`, `Timestamp` and `Notes`) "
            "are ignored by the model and kept in the download. Messy formatting is fine: "
            "`%`, `£`, commas and followers in thousands are handled."
        )
        uploaded = st.file_uploader(
            "Upload campaign CSV",
            type=["csv"],
            help="Raw or messy formatting is fine: %, £, commas and followers in thousands are handled.",
        )

    if uploaded is None:
        with st.container(border=True):
            st.markdown("**No file uploaded yet**")
            st.caption(
                "Upload a CSV to clean the data, visualise predictions and download the "
                "scored campaigns. A sample messy file is `messy_test_data.csv` in the project root."
            )
    else:
        outcome = score_batch(uploaded.getvalue())

        if "error" in outcome:
            st.error(outcome["error"], icon=":material/error:")
            if outcome.get("found"):
                st.caption(
                    "Columns found in the upload: "
                    + ", ".join(f"`{col}`" for col in outcome["found"])
                )
        else:
            with st.container(horizontal=True):
                st.metric("Rows scored", f"{outcome['rows']:,}", border=True)
                st.metric(
                    "Rows outside training range",
                    f"{outcome['outside_count']:,}",
                    border=True,
                )
                st.metric(
                    "Values imputed",
                    f"{sum(outcome['imputed'].values()):,}",
                    border=True,
                )

            if outcome["warnings"]:
                for warning in outcome["warnings"]:
                    st.warning(warning, icon=":material/warning:")
                st.caption(
                    "Rows with any input outside the training ranges are marked "
                    '"Yes" in the predictions table; treat those predictions as extrapolations.'
                )
            else:
                st.caption(
                    "All cleaned inputs fall within the training ranges; predictions are interpolations."
                )

            result = outcome["result"]
            mean_prediction = float(result["Predicted sales (units)"].mean())

            chart_left, chart_right = st.columns(2, gap="medium")
            with chart_left:
                with st.container(border=True):
                    st.markdown("**Predicted sales distribution**")
                    render_chart(build_batch_histogram(result), height=260)
                    st.caption(f"Mean predicted sales: {mean_prediction:,.0f} units.")
            with chart_right:
                with st.container(border=True):
                    st.markdown("**Ad spend vs predicted sales**")
                    scatter_chart = build_batch_scatter(result)
                    if scatter_chart is not None:
                        render_chart(scatter_chart, height=260)
                        st.caption(
                            "Each dot is a campaign; blue is within range, amber is outside range."
                        )
                    else:
                        st.caption("No plottable rows available for this chart.")

            with st.container(border=True):
                st.markdown("**Predictions**")
                st.dataframe(
                    result,
                    hide_index=True,
                    column_config={
                        "Predicted sales (units)": st.column_config.NumberColumn(format="%d"),
                        "Approx. low (units)": st.column_config.NumberColumn(format="%d"),
                        "Approx. high (units)": st.column_config.NumberColumn(format="%d"),
                    },
                )
                st.caption(
                    f"Blank/`None` feature cells were missing or invalid and imputed with "
                    f"training medians during prediction. Approximate range columns are the "
                    f"point estimate ± the cross-validated RMSE ({rmse:,.0f} units), clipped at 0."
                )
                st.download_button(
                    "Download predictions CSV",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="campaign_sales_predictions.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )

            with st.expander("Cleaning summary and cleaned preview", icon=":material/cleaning_services:"):
                st.dataframe(outcome["summary"], hide_index=True)
                st.caption(
                    "Values imputed = missing or invalid cells replaced with the "
                    "median learned from the training data."
                )
                st.markdown("**Cleaned preview (first 50 rows)**")
                st.dataframe(outcome["preview"].head(50), hide_index=True)

# ---------------------------------------------------------------------------
# Tab 3: Model insights
# ---------------------------------------------------------------------------
with tab_insights:
    st.markdown("#### Cross-validation performance")
    with st.container(horizontal=True):
        st.metric("CV RMSE", f"{metrics['cv_rmse']:,.0f} units", border=True)
        st.metric("CV R²", f"{metrics['cv_r2']:.3f}", border=True)
        st.metric("CV MAE", f"{metrics['cv_mae']:,.0f} units", border=True)
        st.metric("Tuned alpha", f"{metrics['alpha']:g}", border=True)

    st.caption(
        f"{metrics['cv_folds']}-fold cross-validation on {metrics['train_rows']:,} training rows. "
        f"CV RMSE = {metrics['cv_rmse']:,.0f} ± {metrics['cv_rmse_std']:,.0f} units; "
        f"CV R² = {metrics['cv_r2']:.3f} ± {metrics['cv_r2_std']:.3f}; "
        f"CV MAE = {metrics['cv_mae']:,.0f} ± {metrics['cv_mae_std']:,.0f} units. "
        "All figures are read from `metrics.json`."
    )

    std_coefs = metrics["standardized_coefficients"]
    raw_coefs = metrics["raw_coefficients"]
    importance = metrics["relative_importance_pct"]
    coef_rows = []
    for feature in CORE_FEATURES:
        scenario_label, scenario_step = SCENARIOS[feature]
        coef_rows.append(
            {
                "Feature": DISPLAY_NAMES[feature],
                "Standardized coefficient (units per +1 SD)": float(std_coefs[feature]),
                "Relative importance (%)": float(importance[feature]),
                "Scenario": scenario_label,
                "Associated sales difference (units)": float(
                    raw_coefs[feature] * scenario_step
                ),
            }
        )
    coef_df = pd.DataFrame(coef_rows).sort_values(
        "Relative importance (%)", ascending=False
    )
    folds_df = pd.DataFrame(metrics["fold_metrics"]).rename(
        columns={"fold": "Fold", "rmse": "RMSE (units)", "mae": "MAE (units)", "r2": "R²"}
    )

    st.space("small")
    chart_left, chart_right = st.columns([1.05, 1], gap="medium")
    with chart_left:
        with st.container(border=True):
            st.markdown("**RMSE across folds**")
            render_chart(
                build_fold_chart(pd.DataFrame(metrics["fold_metrics"]), rmse),
                height=260,
            )
            st.caption(
                f"Dashed line is the {metrics['cv_folds']}-fold mean CV RMSE "
                f"({rmse:,.0f} units). Lower is better."
            )
    with chart_right:
        with st.container(border=True):
            st.markdown("**Feature importance**")
            render_chart(build_importance_chart(coef_df), height=260)
            st.caption(
                "Share of absolute standardized coefficient magnitude. "
                "Associations in historical data, not causal effects."
            )

    try:
        scatter_df = get_training_scatter()
    except Exception:
        scatter_df = None

    scatter_col, summary_col = st.columns([1.55, 1], gap="medium")
    with scatter_col:
        with st.container(border=True):
            st.markdown("**Actual vs predicted sales**")
            if scatter_df is not None:
                render_chart(build_scatter_chart(scatter_df), height=320)
                st.caption(
                    "In-sample view on a random sample of up to 1,200 training campaigns; "
                    "dashed line is perfect prediction. Use the CV metrics above as the "
                    "out-of-sample benchmark."
                )
            else:
                st.caption("Training data not available for this chart.")
    with summary_col:
        with st.container(border=True):
            st.markdown("**Model card**")
            st.markdown(
                f"""
- **Model:** {metrics['model_type']}
- **Target:** {metrics['target']}
- **Features:** {", ".join(DISPLAY_NAMES[f] for f in CORE_FEATURES)}
- **Tuned alpha:** {metrics['alpha']:g}
- **Training rows:** {metrics['train_rows']:,}
- **Target range:** {metrics['target_min']:,.0f}–{metrics['target_max']:,.0f} units
- **Generated:** {str(metrics['generated_at_utc'])[:10]}
- **scikit-learn:** {metrics['versions']['scikit-learn']}
"""
            )

    st.space("small")
    with st.container(border=True):
        st.markdown("**Feature associations**")
        st.caption(
            "Coefficients describe historical associations between campaign attributes "
            "and predicted sales. They are not causal effects: changing a feature will "
            "not necessarily change sales by the amount shown."
        )
        st.dataframe(
            coef_df,
            hide_index=True,
            column_config={
                "Standardized coefficient (units per +1 SD)": st.column_config.NumberColumn(
                    format="%.1f"
                ),
                "Relative importance (%)": st.column_config.NumberColumn(format="%.1f"),
                "Associated sales difference (units)": st.column_config.NumberColumn(
                    format="%+.0f"
                ),
            },
        )

    with st.expander("Fold details and alpha tuning results", icon=":material/tune:"):
        st.markdown("**Fold-by-fold metrics**")
        st.dataframe(folds_df, hide_index=True)
        st.markdown("**Alpha tuning results**")
        alpha_df = pd.DataFrame(metrics["alpha_search"]).rename(
            columns={
                "alpha": "Alpha",
                "cv_rmse": "CV RMSE (units)",
                "cv_rmse_std": "CV RMSE std",
            }
        )
        st.dataframe(
            alpha_df,
            hide_index=True,
            column_config={
                "Alpha": st.column_config.NumberColumn(format="%g"),
                "CV RMSE (units)": st.column_config.NumberColumn(format="%.2f"),
                "CV RMSE std": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.caption(f"Selected alpha: {metrics['alpha']:g}")

    st.space("small")
    rules_col, limits_col = st.columns(2, gap="medium")
    with rules_col:
        with st.container(border=True):
            st.markdown("**Data cleaning rules**")
            st.markdown(
                f"""
- Formatting is stripped before parsing: `%` from **EngagementRate (%)**, `£` and `,` from **AdSpend (GBP)**, and `,` from **Followers**.
- **Followers** between 0 and 1,000 are treated as recorded in thousands and multiplied by 1,000.
- Impossible or corrupted values are treated as missing: Followers ≤ 0 or > 1,000,000; engagement < 0% or > 100%; ad spend < £0 or > £50,000; content quality outside 1-10.
- Missing and invalid values are imputed with medians learned inside each cross-validation fold, so validation data never leaks into training.
- Features are standardised before fitting Ridge regression; alpha is tuned by {metrics['cv_folds']}-fold cross-validation.
- `ID`, `Timestamp` and `Notes` are ignored by the model; only the four campaign features above are used.
- Values treated as missing before imputation in the training data: {", ".join(f"{DISPLAY_NAMES[f]} {int(count):,}" for f, count in metrics["cleaned_missing_values_in_train"].items())}.
"""
            )
    with limits_col:
        with st.container(border=True):
            st.markdown("**Limitations**")
            rmse_percent_of_mean = (
                metrics["cv_rmse"] / metrics["target_mean"] * 100.0
                if metrics["target_mean"]
                else float("nan")
            )
            st.markdown(
                f"""
- The model is **associational**: coefficients and predictions reflect patterns in historical data, not proven causal effects of spend, reach, quality or engagement.
- Performance is modest: cross-validated R² is {metrics["cv_r2"]:.3f}, and a typical error is about {metrics["cv_rmse"]:,.0f} units (roughly {rmse_percent_of_mean:.0f}% of mean sales of {metrics["target_mean"]:,.0f} units). Many other factors are not in the data.
- The approximate ±RMSE range is a 1-sigma band, not a guarantee; individual campaign outcomes can fall further from the point estimate.
- Predictions outside the training ranges are extrapolations. Training ranges: Followers {format_feature_value("Followers", training_ranges["Followers"][0])}-{format_feature_value("Followers", training_ranges["Followers"][1])}; engagement {format_feature_value("EngagementRate (%)", training_ranges["EngagementRate (%)"][0])}-{format_feature_value("EngagementRate (%)", training_ranges["EngagementRate (%)"][1])}; ad spend {format_feature_value("AdSpend (GBP)", training_ranges["AdSpend (GBP)"][0])}-{format_feature_value("AdSpend (GBP)", training_ranges["AdSpend (GBP)"][1])}; quality {format_feature_value("ContentQuality", training_ranges["ContentQuality"][0])}-{format_feature_value("ContentQuality", training_ranges["ContentQuality"][1])}.
- The model is linear and uses only the four base features; it does not model interactions, seasonality, or diminishing returns. Those were not found to help in the notebook analysis, but may matter in new data.
- Cleaning heuristics are assumptions: for example, a genuine campaign with fewer than 1,000 followers would be misread as thousands, and values above the outlier thresholds are replaced with medians.
- Uploaded data must use the same column names and units as the training data. The model should be retrained if campaign dynamics drift.
- Artifacts are tied to the pinned library versions in `requirements.txt`; `model.joblib` was generated with scikit-learn {metrics["versions"]["scikit-learn"]}.
"""
            )
