"""Streamlit AppTest smoke and interaction tests for app.py."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _new_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception, f"Unexpected app exception: {at.exception}"
    return at


def test_app_loads_without_exceptions_and_shows_default_prediction():
    at = _new_app()
    metrics = {m.label: m.value for m in at.metric}
    assert "Predicted sales" in metrics
    assert "units" in metrics["Predicted sales"]
    assert "Approximate range" in metrics
    assert len(at.warning) == 0


def test_followers_in_thousands_shows_info_not_extrapolation_warning():
    at = _new_app()
    followers_input = next(w for w in at.number_input if w.label == "Followers")
    followers_input.set_value(85).run()
    assert not at.exception
    assert len(at.warning) == 0
    assert any("thousands" in info.value for info in at.info)


def test_invalid_content_quality_shows_median_imputation_not_extrapolation():
    at = _new_app()
    quality_input = next(w for w in at.number_input if w.label == "Content quality (1-10)")
    quality_input.set_value(0.0).run()
    assert not at.exception
    assert len(at.warning) == 0
    assert any("training median" in info.value for info in at.info)


def test_out_of_range_followers_triggers_extrapolation_warning():
    at = _new_app()
    followers_input = next(w for w in at.number_input if w.label == "Followers")
    followers_input.set_value(250_000).run()
    assert not at.exception
    assert any("extrapolation" in w.value.lower() for w in at.warning)


def test_switching_to_90_percent_interval_widens_range():
    at = _new_app()
    default_range = next(m.value for m in at.metric if m.label == "Approximate range")
    interval_ctrl = next(w for w in at.segmented_control if w.label == "Uncertainty band")
    interval_ctrl.set_value("90% (empirical)").run()
    assert not at.exception
    wide_range = next(m.value for m in at.metric if m.label == "Approximate range")

    def _span(text: str) -> int:
        lo_s, hi_s = text.replace("units", "").replace(",", "").split("–")
        return int(hi_s.strip()) - int(lo_s.strip())

    assert _span(wide_range) > _span(default_range)


def test_preset_button_updates_prediction():
    at = _new_app()
    base_pred = next(m.value for m in at.metric if m.label == "Predicted sales")
    high_btn = next(b for b in at.button if b.label == "High-reach creator")
    high_btn.click().run()
    assert not at.exception
    high_pred = next(m.value for m in at.metric if m.label == "Predicted sales")
    assert int(high_pred.split()[0].replace(",", "")) > int(base_pred.split()[0].replace(",", ""))


def test_batch_sample_dataset_button_scores_all_rows_and_filters():
    at = _new_app()
    sample_btn = next(b for b in at.button if b.label == "Load sample dataset")
    sample_btn.click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics.get("Rows scored") == "2,000"
    assert "Total predicted sales" in metrics

    row_filter = next(w for w in at.segmented_control if w.label == "Filter rows")
    row_filter.set_value("Has imputed values").run()
    assert not at.exception


def test_out_of_fold_diagnostic_views_render_cleanly():
    at = _new_app()
    diag_ctrl = next(w for w in at.segmented_control if w.label == "Diagnostic view")
    for option in ("Residuals vs predicted", "Residual distribution", "Actual vs predicted"):
        diag_ctrl.set_value(option).run()
        assert not at.exception
