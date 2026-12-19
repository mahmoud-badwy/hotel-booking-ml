import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.artifacts.loader import load_artifact
from src.artifacts.saver import save_artifact
from src.classification.baseline import run_baseline
from src.classification.data import (
    clean_classification_rows,
    load_classification_config,
    load_classification_data,
)
from src.classification.evaluate import cross_validate_pipeline
from src.classification.models import build_tuned_logistic_classifier
from src.classification.pipeline import build_classification_pipeline
from src.classification.predict import predict
from src.classification.tune import tune_logistic, tune_model
from src.features.classification_features import (
    FEATURES,
    FORBIDDEN,
    TARGET,
    add_classification_features,
)
from src.preprocessing.classification_preprocessing import (
    build_classification_preprocessor,
    resolve_features,
)


def _booking(**kw):
    row = dict(
        IsCanceled=0, LeadTime=10, ArrivalDateYear=2016, ArrivalDateMonth="July ",
        ArrivalDateWeekNumber=27, ArrivalDateDayOfMonth=1, StaysInWeekendNights=1,
        StaysInWeekNights=2, Adults=2, Children=0.0, Babies=0, Meal="HB   ",
        Country="PRT", MarketSegment="Online TA", DistributionChannel="TA/TO",
        IsRepeatedGuest=0, PreviousCancellations=0, PreviousBookingsNotCanceled=0,
        ReservedRoomType="A ", AssignedRoomType="A", BookingChanges=0,
        DepositType="No Deposit", Agent="NULL", Company="NULL", DaysInWaitingList=0,
        CustomerType="Transient", ADR=100.0, RequiredCarParkingSpaces=0,
        TotalOfSpecialRequests=0, ReservationStatus="Check-Out",
        ReservationStatusDate="2016-07-03",
    )
    row.update(kw)
    return row


@pytest.fixture(scope="session")
def cls_cfg():
    return load_classification_config()


@pytest.fixture()
def cls_df(raw_df):
    rng = np.random.default_rng(3)
    df = raw_df.drop(columns=["ArrivalDateYear"]).copy()
    df["ArrivalDateWeekNumber"] = rng.integers(1, 53, len(df))
    return df


@pytest.fixture()
def y_cls(cls_df):
    rng = np.random.default_rng(7)
    logits = 0.01 * (cls_df["LeadTime"] - 100) + 1.2 * (cls_df["DepositType"] == "Non Refund").astype(float)
    probs = 1.0 / (1.0 + np.exp(-logits))
    return pd.Series((rng.random(len(cls_df)) < probs).astype(int), name="IsCanceled")


# ---------- leakage guard & test lock ----------
def test_forbidden_columns_not_used(cls_cfg):
    f = resolve_features(cls_cfg)
    used = set(f["skewed_numeric"]) | set(f["numeric"]) | set(f["categorical"])
    assert not used & (set(FORBIDDEN) | {TARGET, "Company"})
    assert len(FEATURES) == len(set(FEATURES))


@pytest.mark.parametrize("bad", [
    "IsCanceled", "ReservationStatus", "ReservationStatusDate",
    "AssignedRoomType", "BookingChanges", "ADR", "DaysInWaitingList",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "ArrivalDateYear",
])
def test_guard_raises_if_forbidden_added(cls_cfg, bad):
    cfg = copy.deepcopy(cls_cfg)
    cfg["input_columns"].append(bad)
    with pytest.raises(ValueError):
        resolve_features(cfg)


def test_test_set_is_locked():
    with pytest.raises(PermissionError):
        load_classification_data("test")


# ---------- cleaning & feature engineering ----------
def test_cleaning_rules_and_adr_kept(cls_cfg):
    frame = pd.DataFrame([
        _booking(ADR=0.0),
        _booking(ADR=-5.0),
        _booking(ADR=5400.0),
        _booking(Adults=0, Children=np.nan, Babies=0),
        _booking(StaysInWeekendNights=0, StaysInWeekNights=0),
    ])
    cleaned, report = clean_classification_rows(frame, cls_cfg)
    assert cleaned.index.tolist() == [0, 1, 2]
    assert report["dropped_zero_guests"] == 1
    assert report["dropped_zero_nights"] == 1


def test_feature_engineering_normalizes_agent_company_and_strings():
    frame = pd.DataFrame([
        _booking(Agent="NULL", Company="NULL", Meal="HB   "),
        _booking(Agent=7.0, Company="223", Meal="BB"),
    ])
    out = add_classification_features(frame)
    assert list(out.columns) == FEATURES
    assert out["HasCompany"].tolist() == [0, 1]
    assert out["Agent"].tolist() == ["NoAgent", "7"]
    assert out["Meal"].tolist() == ["HB", "BB"]


# ---------- preprocessing ----------
def test_preprocessor_no_nan_and_unseen_category(cls_cfg, cls_df):
    pre = build_classification_preprocessor(cls_cfg, scale=True).fit(cls_df.iloc[:200])
    test = cls_df.iloc[200:].copy()
    test.loc[test.index[0], "Country"] = "ZZZ"
    out = pre.transform(test)
    assert not np.isnan(out).any()


def test_scaler_fitted_on_train_only(cls_cfg, cls_df):
    train, other = cls_df.iloc[:200], cls_df.iloc[200:]
    pre = build_classification_preprocessor(cls_cfg, scale=True).fit(train)
    pre.transform(other)
    scaler = pre.named_steps["columns"].named_transformers_["skewed"].named_steps["scaler"]
    expected = np.log1p(train[["LeadTime", "PreviousCancellations", "PreviousBookingsNotCanceled"]])
    assert np.allclose(scaler.mean_, expected.mean().values)


# ---------- pipeline, baseline & Optuna tuning ----------
@pytest.mark.parametrize("model", ["dummy", "logistic", "random_forest", "decision_tree"])
def test_pipeline_fit_predict(cls_cfg, cls_df, y_cls, model):
    params = {"n_estimators": 10} if model == "random_forest" else None
    pipe = build_classification_pipeline(model, cls_cfg, params=params).fit(cls_df, y_cls)
    proba = pipe.predict_proba(cls_df)
    assert proba.shape == (len(cls_df), 2) and np.isfinite(proba).all()


def test_logistic_baseline_and_optuna_tuning(cls_cfg, cls_df, y_cls):
    base_pipe, base_cv, _ = run_baseline("logistic", cls_df, y_cls, cls_cfg=cls_cfg, n_splits=3, seed=42)
    assert "cv_f1_mean" in base_cv and 0.0 <= base_cv["cv_f1_mean"] <= 1.0

    tuned = tune_logistic(cls_df, y_cls, cls_cfg=cls_cfg, n_trials=3, n_splits=3, seed=42)
    assert set(tuned["best_params"]) == {"penalty", "C", "class_weight"}
    assert tuned["fitted_pipeline"].predict_proba(cls_df).shape == (len(cls_df), 2)

    clf = build_tuned_logistic_classifier(tuned["best_params"], seed=42)
    assert clf is not None


@pytest.mark.parametrize("model", ["decision_tree", "random_forest"])
def test_tree_baseline_and_grid_tuning(cls_cfg, cls_df, y_cls, model):
    cfg = copy.deepcopy(cls_cfg)
    if model == "decision_tree":
        cfg["tuning"]["decision_tree"] = {"max_depth": [2, 4], "min_samples_leaf": [1], "class_weight": [None]}
    else:
        cfg["tuning"]["random_forest"] = {"n_estimators": [10], "max_depth": [4], "class_weight": [None]}

    _, base_cv, _ = run_baseline(model, cls_df, y_cls, cls_cfg=cfg, n_splits=2, seed=42)
    assert "cv_f1_mean" in base_cv and 0.0 <= base_cv["cv_f1_mean"] <= 1.0

    tuned = tune_model(model, cls_df, y_cls, cls_cfg=cfg, n_splits=2, seed=42)
    assert tuned["fitted_pipeline"].predict_proba(cls_df).shape == (len(cls_df), 2)
    assert "cv_f1_mean" in tuned["cv_scores"]


def test_pca_and_lda_in_pipeline(cls_cfg, cls_df, y_cls):
    for reducer in [PCA(n_components=0.9, svd_solver="full"), LinearDiscriminantAnalysis(n_components=1)]:
        pipe = build_classification_pipeline("logistic", cls_cfg, scale=True, reduction=reducer)
        scores = cross_validate_pipeline(pipe, cls_df, y_cls, n_splits=3, seed=42)
        assert np.isfinite(scores["cv_roc_auc_mean"])


# ---------- inference & artifact roundtrip ----------
def test_predict_without_fit_and_bad_inputs(cls_cfg, cls_df, y_cls, tmp_path, monkeypatch):
    pipe = build_classification_pipeline("logistic", cls_cfg).fit(cls_df, y_cls)
    save_artifact(pipe, "classification", "selected_model", metadata={"artifact": "logistic_baseline", "cv_f1": 0.5}, base_dir=tmp_path)
    loaded, _ = load_artifact("classification", "selected_model", base_dir=tmp_path)
    assert np.allclose(pipe.predict_proba(cls_df), loaded.predict_proba(cls_df))

    def forbidden(*args, **kwargs):
        pytest.fail("Inference retrained the model")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    cfg = {"paths": {"artifacts_dir": str(tmp_path)}}
    sample = {k: v for k, v in _booking().items() if k in cls_df.columns}
    res = predict(sample, model_name="selected_model", cfg=cfg)
    assert res["IsCanceled"] in (0, 1)
    assert 0.0 <= res["cancellation_probability"] <= 1.0

    with pytest.raises(ValueError):
        predict({**sample, "ADR": 120.0}, model_name="selected_model", cfg=cfg)
    with pytest.raises(ValueError):
        predict({**sample, "Adults": 0, "Children": 0, "Babies": 0}, model_name="selected_model", cfg=cfg)
