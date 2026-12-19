import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.classification.data import load_classification_data
from src.classification.pipeline import build_classification_pipeline
from src.classification.predict import predict_cancellation
from src.data.loader import load_clean_data
from src.data.split import get_splits
from src.features.classification_features import EXCLUDED, P1, POLICIES, clean_booking_data
from src.utils.config import load_config, resolve
from src.classification.evaluate import make_cv
from src.classification.tune import run_search

def test_policies():
    for columns in POLICIES.values():
        assert set(columns).isdisjoint(EXCLUDED)
    assert POLICIES["P2"] == P1 + ["DepositType"]
    assert POLICIES["P3"] == P1 + ["Country"]

def test_shared_split_and_duplicates():
    config = load_config()
    data = load_clean_data(config)
    dev, test = get_splits(config, data)
    assert len(data) == 53428
    assert len(dev) == 42742 and len(test) == 10686
    assert not set(dev) & set(test)
    assert data.iloc[test].duplicated().sum() == 0

def test_cleaning_is_stateless():
    row = pd.DataFrame([{"Meal": " BB ", "Agent": "9.0", "LeadTime": 5}])
    before = row.copy(deep=True)
    result = clean_booking_data(row)
    assert result.iloc[0]["Meal"] == "BB"
    assert result.iloc[0]["Agent"] == "9"
    pd.testing.assert_frame_equal(row, before)

def test_missing_and_unseen_categories():
    features, labels = load_classification_data("dev")
    pipeline = build_classification_pipeline("logistic")
    pipeline.fit(features.iloc[:1000], labels.iloc[:1000])
    booking = features.iloc[[1000]].copy()
    booking["Agent"] = "999999"
    booking["Meal"] = None
    probability = pipeline.predict_proba(booking)[0, 1]
    assert 0 <= probability <= 1

def test_pipeline_reduction_order():
    assert list(build_classification_pipeline("logistic", reduction="pca").named_steps) == ["prep", "reduction", "model"]
    assert not hasattr(build_classification_pipeline("logistic", reduction="pca").named_steps["prep"], "transformers_")
    assert isinstance(build_classification_pipeline("logistic", reduction="pca").named_steps["reduction"], PCA)
    lda = build_classification_pipeline("logistic", reduction="lda").named_steps["reduction"]
    assert isinstance(lda, LinearDiscriminantAnalysis)
    assert lda.n_components == 1

def test_saved_prediction_matches_pipeline():
    path = resolve("artifacts/classification/best_pipeline.joblib")
    assert path.exists()
    model = joblib.load(path)
    features, labels = load_classification_data("dev")
    booking = features.iloc[0].to_dict()
    actual = predict_cancellation(booking)
    expected = float(model.predict_proba(clean_booking_data(pd.DataFrame([booking])))[0, 1])
    assert np.isclose(actual["cancellation_probability"], expected)
    assert actual["IsCanceled"] == int(model.predict(clean_booking_data(pd.DataFrame([booking])))[0])
    without_meal = dict(booking)
    without_meal.pop("Meal")
    missing_result = predict_cancellation(without_meal)
    assert 0 <= missing_result["cancellation_probability"] <= 1



def test_prediction_rejects_outcome_fields():
    features, labels = load_classification_data("dev")
    booking = features.iloc[0].to_dict()
    booking["ReservationStatus"] = "Canceled"
    import pytest
    with pytest.raises(ValueError):
        predict_cancellation(booking)

def test_overfitting_results_and_seed():
    report = pd.read_csv(resolve("outputs/classification/overfitting_report.csv"))
    assert len(report) == 9
    assert {"train_f1_mean", "cv_f1_mean", "gap_f1", "train_roc_auc_mean",
            "cv_roc_auc_mean", "gap_roc_auc", "overfit"} <= set(report)
    assert report["config"].is_unique
    assert report.loc[report.config.isin(["DT_baseline", "RF_baseline"]), "overfit"].all()
    assert not report.loc[report.config.str.endswith(("tuned", "PCA", "LDA")), "overfit"].any()
    assert make_cv(5, 42).random_state == 42

def test_tuning_uses_only_supplied_development_rows(tmp_path, monkeypatch):
    features, labels = load_classification_data("dev")
    import src.classification.data as classification_data
    monkeypatch.setattr(classification_data, "load_classification_data",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Unexpected data load")))
    model = build_classification_pipeline("decision_tree", 42)
    fitted, settings, duration, plan, score = run_search(
        "DT_tuned", model, features.iloc[:200], labels.iloc[:200], 42,
        make_cv(2, 42), tmp_path, lambda *args: None,
        "grid", {"model__max_depth": [3, 4]}, 2)
    assert settings["model__max_depth"] in [3, 4]
    assert plan["candidates"] == 2
