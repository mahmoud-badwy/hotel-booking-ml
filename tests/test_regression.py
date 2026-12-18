import copy

import numpy as np
import pandas as pd
import pytest

from src.artifacts.loader import load_artifact
from src.artifacts.saver import save_artifact
from src.features.regression_features import add_regression_features
from src.preprocessing.regression_preprocessing import (
    build_regression_preprocessor, resolve_features)
from src.regression.data import clean_regression_rows, load_regression_data
from src.regression.evaluate import cross_validate_pipeline
from src.regression.pipeline import build_regression_pipeline


# ---------- leakage guard ----------
def test_forbidden_columns_not_used(reg_cfg):
    f = resolve_features(reg_cfg)
    used = set(f["input_columns"]) | set(f["numeric_plain"]) | set(f["numeric_log"]) | set(f["categorical"])
    assert not used & set(reg_cfg["forbidden"])


@pytest.mark.parametrize("bad", ["AssignedRoomType", "ReservationStatus", "IsCanceled",
                                 "BookingChanges", "RequiredCarParkingSpaces"])
def test_guard_raises_if_forbidden_added(reg_cfg, bad):
    cfg = copy.deepcopy(reg_cfg)
    cfg["input_columns"].append(bad)
    with pytest.raises(ValueError):
        resolve_features(cfg)


def test_test_set_is_locked():
    with pytest.raises(PermissionError):
        load_regression_data("test")


# ---------- cleaning ----------
def test_cleaning_rules(reg_cfg):
    df = pd.DataFrame({"ADR": [0.0, -1.0, 50.0, 120.0, 5400.0, np.nan]})
    out, rep = clean_regression_rows(df, reg_cfg)
    assert out["ADR"].tolist() == [50.0, 120.0]
    assert rep["dropped_adr_gt_max"] == 1 and rep["dropped_missing_target"] == 1


# ---------- feature engineering ----------
def test_engineered_values(raw_df):
    row = raw_df.iloc[[5]].copy()
    row[["StaysInWeekendNights", "StaysInWeekNights", "Adults", "Babies"]] = [1, 3, 2, 1]
    row["Children"] = 2.0
    row["Country"] = "PRT"
    row["Agent"] = "9"
    row["Company"] = None
    row[["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"]] = [2016, "July", 1]
    out = add_regression_features(row).iloc[0]
    assert out["total_nights"] == 4
    assert out["total_guests"] == 5
    assert out["has_children"] == 1 and out["has_agent"] == 1
    assert out["has_company"] == 0 and out["is_domestic"] == 1
    assert out["arrival_weekday"] == "Friday"          # 1 July 2016 was a Friday


def test_missing_markers_handled(raw_df):
    raw_df["Agent"] = raw_df["Agent"].astype(object)   # a web form may send numbers
    raw_df.loc[0, "Agent"] = "NULL"
    raw_df.loc[1, "Agent"] = 6.0          # float from a form must equal "6"
    raw_df.loc[2, "Agent"] = "6"
    out = add_regression_features(raw_df)
    assert out.loc[0, "Agent"] == "Unknown" and out.loc[0, "has_agent"] == 0
    assert out.loc[1, "Agent"] == out.loc[2, "Agent"] == "6"


# ---------- preprocessing ----------
def test_preprocessor_no_nan_and_unseen_category(reg_cfg, raw_df):
    pre = build_regression_preprocessor(reg_cfg, scale=True).fit(raw_df.iloc[:200])
    test = raw_df.iloc[200:].copy()
    test.loc[test.index[0], "Country"] = "ZZZ"        # never seen in training
    out = pre.transform(test)
    assert not np.isnan(out).any()


def test_scaler_fitted_on_train_only(reg_cfg, raw_df):
    train, other = raw_df.iloc[:200], raw_df.iloc[200:]
    pre = build_regression_preprocessor(reg_cfg, scale=True).fit(train)
    pre.transform(other)                               # transforming must not change fitted stats
    scaler = pre.named_steps["columns"].named_transformers_["num_log"].named_steps["scale"]
    expected = np.log1p(train[["LeadTime"]].assign(
        total_nights=train.StaysInWeekendNights + train.StaysInWeekNights,
        PreviousCancellations=train.PreviousCancellations,
        PreviousBookingsNotCanceled=train.PreviousBookingsNotCanceled)
        [["LeadTime", "total_nights", "PreviousCancellations", "PreviousBookingsNotCanceled"]])
    assert np.allclose(scaler.mean_, expected.mean().values)


# ---------- pipeline ----------
@pytest.mark.parametrize("model", ["ridge", "random_forest", "xgboost"])
def test_pipeline_fit_predict(reg_cfg, raw_df, y_synth, model):
    if model == "random_forest":
        params = {"n_estimators": 10}
    elif model == "xgboost":
        params = {"n_estimators": 10}
    else:
        params = None
    pipe = build_regression_pipeline(model, reg_cfg, params=params).fit(raw_df, y_synth)
    pred = pipe.predict(raw_df)
    assert pred.shape == (len(raw_df),) and np.isfinite(pred).all()


def test_pca_pipeline_fit_predict(reg_cfg, raw_df, y_synth):
    from src.regression.pipeline import build_pca_regression_pipeline
    pipe = build_pca_regression_pipeline("ridge", reg_cfg, n_components=0.95, seed=42).fit(raw_df, y_synth)
    pred = pipe.predict(raw_df)
    assert pred.shape == (len(raw_df),) and np.isfinite(pred).all()


def test_log_target_returns_euros(reg_cfg, raw_df, y_synth):
    pipe = build_regression_pipeline("ridge", reg_cfg, log_target=True).fit(raw_df, y_synth)
    pred = pipe.predict(raw_df)
    assert 20 < pred.mean() < 300                      # euro scale, not log scale


def test_cv_is_reproducible(reg_cfg, raw_df, y_synth):
    a = cross_validate_pipeline(build_regression_pipeline("ridge", reg_cfg), raw_df, y_synth, 3, 42)
    b = cross_validate_pipeline(build_regression_pipeline("ridge", reg_cfg), raw_df, y_synth, 3, 42)
    assert a["cv_mae_mean"] == b["cv_mae_mean"]


def test_baseline_beats_mean_floor(reg_cfg, raw_df, y_synth):
    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import Pipeline
    from src.preprocessing.regression_preprocessing import build_regression_preprocessor
    dummy = Pipeline([("pre", build_regression_preprocessor(reg_cfg, scale=False)), ("m", DummyRegressor())])
    d_res = cross_validate_pipeline(dummy, raw_df, y_synth, 3, 42)
    r_res = cross_validate_pipeline(build_regression_pipeline("ridge", reg_cfg), raw_df, y_synth, 3, 42)
    assert r_res["cv_mae_mean"] < d_res["cv_mae_mean"]


# ---------- artifacts ----------
def test_artifact_roundtrip(reg_cfg, raw_df, y_synth, tmp_path):
    pipe = build_regression_pipeline("ridge", reg_cfg).fit(raw_df, y_synth)
    save_artifact(pipe, "regression", "t", metadata={"x": 1}, base_dir=tmp_path)
    loaded, meta = load_artifact("regression", "t", base_dir=tmp_path)
    assert np.allclose(pipe.predict(raw_df), loaded.predict(raw_df))
    assert meta["x"] == 1 and "sklearn" in meta


def test_load_missing_artifact_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Regenerate"):
        load_artifact("regression", "nope", base_dir=tmp_path)
