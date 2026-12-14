import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.classification.data import data
from src.classification.models import MODEL_NAMES, get_model
from src.classification.evaluate import folds as make_folds
from src.classification.pipeline import pipeline
from src.classification.predict import predict
from src.classification.report import code_hash, folder
from src.features.classification_features import historical_inputs, booking_dates, calendar_features
from src.artifacts.loader import load_artifact
from src.utils.config import load_config

cfg = load_config()
out = folder(cfg)
sample = {"BookingDate": "2016-07-15", "IsRepeatedGuest": 0}


def test_booking_date():
    frame = pd.DataFrame({"ArrivalDateYear": [2016, 2017], "ArrivalDateMonth": ["March", "January"],
                          "ArrivalDateDayOfMonth": [1, 1], "LeadTime": [1, 0],
                          "IsRepeatedGuest": [0, 1], "ADR": [5400, -1], "IsCanceled": [1, 0]})
    inputs = historical_inputs(frame)
    assert inputs.BookingDate.tolist() == ["2016-02-29", "2017-01-01"]
    assert calendar_features(inputs).iloc[0].tolist() == [2016, 0, "2", "0"]
    frame["LeadTime"] = -1
    with pytest.raises(ValueError):
        historical_inputs(frame)


@pytest.mark.parametrize("bad", [{}, [], dict(sample, ADR=5), dict(sample, IsCanceled=1),
    dict(sample, BookingDate="2026-02-29"), dict(sample, BookingDate=None),
    dict(sample, IsRepeatedGuest=True), dict(sample, IsRepeatedGuest=2),
    dict(sample, IsRepeatedGuest="1"), dict(sample, IsRepeatedGuest=float("nan"))])
def test_bad_booking(bad):
    with pytest.raises(ValueError):
        predict(bad)


def test_unknown_calendar_category():
    inputs = pd.DataFrame([sample, dict(sample, IsRepeatedGuest=1)])
    fitted = pipeline(get_model("logistic", 42)).fit(inputs, [0, 1])
    unseen = pd.DataFrame([dict(sample, BookingDate="2017-01-01")])
    assert np.isfinite(fitted.predict_proba(unseen)).all()


def test_source_and_split():
    frame, dev, test = data(cfg)
    dates = booking_dates(frame) + pd.to_timedelta(frame.LeadTime, unit="D")
    assert str(dates.min().date()) == "2015-07-01"
    assert str(dates.max().date()) == "2017-08-31"
    assert frame.IsCanceled.value_counts().to_dict() == {0: 37379, 1: 16049}
    assert (frame.ReservationStatus.ne("Check-Out") == frame.IsCanceled).all()
    expected = train_test_split(np.arange(len(frame)), test_size=0.2, random_state=42, stratify=frame.IsCanceled)
    assert np.array_equal(dev, np.sort(expected[0]))
    assert np.array_equal(test, np.sort(expected[1]))
    inputs = historical_inputs(frame.iloc[dev])
    folds = make_folds(inputs, frame.IsCanceled.iloc[dev], cfg)
    saved = pd.read_csv(out / "cv_folds.csv")
    assert sorted(saved.row_index) == sorted(dev)
    for number, (train, val) in enumerate(folds):
        assert set(inputs.BookingDate.iloc[train]).isdisjoint(inputs.BookingDate.iloc[val])
        assert set(saved.loc[saved.validation_fold == number, "row_index"]) == set(dev[val])
        assert frame.IsCanceled.iloc[dev[val]].nunique() == 2


def test_search_and_selection():
    table = pd.read_csv(out / "comparison_cv.csv")
    assert len(table) == 6
    for name, count in zip(MODEL_NAMES, [6, 8, 12]):
        results = pd.read_csv(out / (name + "_search.csv"))
        assert len(results) == count
        scores = results[[f"split{i}_test_f1" for i in range(5)]].to_numpy()
        np.testing.assert_allclose(scores.mean(axis=1), results.mean_test_f1)
        np.testing.assert_allclose(scores.std(axis=1), results.std_test_f1, atol=1e-12)
        rows = table[table.model == name].set_index("configuration")
        assert rows.loc["tuned", "f1"] == pytest.approx(scores.mean(axis=1).max())
        for key, value in json.loads(rows.loc["baseline", "parameters"]).items():
            assert pipeline(get_model(name, 42)).get_params()[key] == value
    best = table[table.configuration == "tuned"].sort_values("f1", ascending=False).iloc[0]
    selected = json.loads((out / "selected_model.json").read_text())
    assert selected["artifact"] == "reviewed_" + best.model + "_tuned"
    assert code_hash() == json.loads((out / "protocol.json").read_text())["code_sha256"]


def test_all_saved_scores():
    frame, dev, test = data(cfg)
    inputs = historical_inputs(frame.iloc[test])
    labels = frame.IsCanceled.iloc[test]
    saved = pd.read_csv(out / "historical_predictions.csv")
    assert np.array_equal(saved.row_index, test)
    assert np.array_equal(saved.IsCanceled, labels)
    table = pd.read_csv(out / "comparison_historical_holdout.csv")
    assert len(table) == 9
    for row in table.itertuples():
        suffix = row.configuration if row.representation == "original" else row.representation
        name = "reviewed_" + row.model + "_" + suffix
        fitted, _ = load_artifact("classification", name)
        assert fitted["preprocessor"].named_transformers_["numeric"].n_samples_seen_ == len(dev)
        scores = fitted.predict_proba(inputs)[:, 1]
        predicted = fitted.predict(inputs)
        np.testing.assert_allclose(saved[name], scores, atol=1e-14)
        assert list(metrics.confusion_matrix(labels, predicted).ravel()) == [row.tn, row.fp, row.fn, row.tp]
        for metric in ["accuracy", "precision", "recall", "f1"]:
            function = getattr(metrics, metric + "_score")
            options = {} if metric == "accuracy" else {"zero_division": 0}
            assert function(labels, predicted, **options) == pytest.approx(getattr(row, metric))
        assert metrics.roc_auc_score(labels, scores) == pytest.approx(row.roc_auc)
        assert metrics.average_precision_score(labels, scores) == pytest.approx(row.average_precision)
    variance = pd.read_csv(out / "pca_variance.csv")
    assert variance.explained_variance.sum() == pytest.approx(1)
    reduced = pd.read_csv(out / "pca_lda_cv.csv")
    assert reduced[reduced.representation == "pca"].components.tolist() == [int((variance.cumulative_variance < .9).sum()) + 1] * 2
    assert reduced[reduced.representation == "lda"].components.tolist() == [1]


def test_inference_without_fit(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Inference retrained the model")
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    result = predict(sample)
    original, _ = load_artifact("classification", result["model"])
    assert result["IsCanceled"] == original.predict(pd.DataFrame([sample]))[0]
    command = [sys.executable, "main.py", "classification", "--action", "predict", "--booking", "docs/example_booking.json"]
    assert json.loads(subprocess.check_output(command)) == result
    for action in ["results", "tuning"]:
        response = subprocess.check_output(command[:4] + [action]).decode()
        assert all(name in response for name in MODEL_NAMES)
