from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str((Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"))

def test_classification_page_and_prediction():
    page = AppTest.from_file(APP, default_timeout=60).run()
    page.sidebar.radio[0].set_value("3. Classification (IsCanceled)").run()
    assert not page.exception
    page.sidebar.radio[0].set_value("5. Live Booking Predictor").run()
    page.radio[0].set_value("Classification (IsCanceled)").run()
    assert not page.exception
    assert len(page.number_input) + len(page.selectbox) + len(page.text_input) >= 18
    page.button[0].click().run()
    assert not page.exception
    assert any("Cancellation probability" in item.label for item in page.metric)

def test_regression_and_clustering_pages_load():
    page = AppTest.from_file(APP, default_timeout=60).run()
    for name in ["2. Regression (ADR)", "4. Clustering"]:
        page.sidebar.radio[0].set_value(name).run()
        assert not page.exception
