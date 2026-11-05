import time

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import build_preprocessor

TASK = "classification"

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",   # PR-AUC
}


def make_cv(random_state: int = 42, n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def get_baseline_models(random_state: int = 42) -> dict:
    """Untuned baseline models (default hyperparameters)."""
    return {
        "Majority-class (reference)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression (baseline)": LogisticRegression(max_iter=1000, random_state=random_state),
    }


def build_pipeline(model) -> Pipeline:
    """Preprocessor + model in one pipeline, so preprocessing is fitted inside each CV fold."""
    return Pipeline([
        ("preprocessor", build_preprocessor(TASK)),
        ("model", model),
    ])


def evaluate_baselines(X_train, y_train, random_state: int = 42) -> pd.DataFrame:
    """5-fold CV on the training set only. Returns a table of mean ± std per metric."""
    cv = make_cv(random_state)
    rows = []
    for name, model in get_baseline_models(random_state).items():
        start = time.time()
        res = cross_validate(build_pipeline(model), X_train, y_train,
                             cv=cv, scoring=SCORING, n_jobs=-1)
        elapsed = time.time() - start

        row = {"model": name}
        for metric in SCORING:
            scores = res[f"test_{metric}"]
            row[metric] = f"{scores.mean():.3f} ± {scores.std():.3f}"
        row["cv_time_sec"] = round(elapsed, 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def get_oof_proba(X_train, y_train, random_state: int = 42):
    """Out-of-fold probability of the positive class for the Logistic Regression baseline."""
    model = get_baseline_models(random_state)["Logistic Regression (baseline)"]
    return cross_val_predict(build_pipeline(model), X_train, y_train,
                             cv=make_cv(random_state), method="predict_proba", n_jobs=-1)[:, 1]