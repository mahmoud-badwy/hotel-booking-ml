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
