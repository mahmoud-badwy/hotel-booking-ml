import json
from pathlib import Path
from streamlit.testing.v1 import AppTest
from src.classification.predict import predict_cancellation
from src.features.classification_features import P1
from src.utils.config import resolve

APP = str((Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"))

def test_classification_page_and_prediction():
    page = AppTest.from_file(APP, default_timeout=60).run()
    page.sidebar.radio[0].set_value("3. Classification (IsCanceled)").run()
    assert not page.exception
    page.sidebar.radio[0].set_value("5. Live Booking Predictor").run()
    page.radio[0].set_value("Classification (IsCanceled)").run()
    assert not page.exception
    assert len(page.number_input) + len(page.selectbox) + len(page.text_input) >= 18
    booking = {
        widget.label: widget.value
        for group in (page.number_input, page.selectbox, page.text_input)
        for widget in group
        if widget.label in P1
    }
    assert set(booking) == set(P1)
    expected = predict_cancellation(booking)
    metadata = json.loads(resolve("artifacts/classification/metadata.json").read_text(encoding="utf-8"))
    page.button[0].click().run()
    assert not page.exception
    metrics = {item.label: item.value for item in page.metric}
    assert metrics["Predicted Cancellation"] == expected["label"]
    assert metrics["Cancellation probability"] == f"{expected['cancellation_probability']:.1%}"
    assert any(f"Development CV F1: {metadata['cv_metrics']['cv_f1_mean']:.4f}" in item.value for item in page.caption)
    assert any(f"historical holdout F1: {metadata['test_metrics']['test_f1']:.4f}" in item.value for item in page.caption)

def test_regression_and_clustering_pages_load():
    page = AppTest.from_file(APP, default_timeout=60).run()
    for name in ["2. Regression (ADR)", "4. Clustering"]:
        page.sidebar.radio[0].set_value(name).run()
        assert not page.exception
