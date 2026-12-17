"""Metrics and cross-validation for Task B (classification)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}

CV_METRICS = list(SCORING)

RESULT_COLUMNS = [
    "task", "model", "config", "representation", "n_train", "params",
    "cv_accuracy_mean", "cv_accuracy_std",
    "cv_precision_mean", "cv_precision_std",
    "cv_recall_mean", "cv_recall_std",
    "cv_f1_mean", "cv_f1_std",
    "cv_roc_auc_mean", "cv_roc_auc_std",
    "cv_average_precision_mean", "cv_average_precision_std",
    "fit_time_s", "tuning_time_s",
    "test_accuracy", "test_precision", "test_recall", "test_f1",
    "test_roc_auc", "test_average_precision",
    "test_tn", "test_fp", "test_fn", "test_tp",
]


def make_cv(n_splits: int = 5, seed: int = 42) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cross_validate_pipeline(pipe, X, y, n_splits: int = 5, seed: int = 42, n_jobs: int = 1) -> dict:
    """Stratified K-fold CV on DEV data only. Pipeline refits inside every fold."""
    res = cross_validate(
        pipe,
        X,
        y,
        cv=make_cv(n_splits, seed),
        scoring=SCORING,
        n_jobs=n_jobs,
        error_score="raise",
    )
    summary = {}
    for key in SCORING:
        vals = res[f"test_{key}"]
        summary[f"cv_{key}_mean"] = float(np.mean(vals))
        summary[f"cv_{key}_std"] = float(np.std(vals))
    summary["fit_time_s"] = float(np.mean(res["fit_time"]))
    return summary


def classification_metrics(y_true, y_pred, y_proba) -> dict:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "average_precision": float(average_precision_score(y_true, y_proba)),
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
        "confusion_matrix": matrix.tolist(),
    }


def evaluate_on_test(pipe, X_test, y_test) -> dict:
    """Final hold-out evaluation. Call once per frozen model."""
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    return classification_metrics(y_test, y_pred, y_proba)


def cv_predictions(pipe, X, y, n_splits: int = 5, seed: int = 42, n_jobs: int = 1) -> pd.Series:
    """Out-of-fold cancellation probabilities on dev (no test data involved)."""
    proba = cross_val_predict(
        pipe, X, y, cv=make_cv(n_splits, seed), method="predict_proba", n_jobs=n_jobs
    )[:, 1]
    return pd.Series(proba, index=y.index, name="pred_proba")
