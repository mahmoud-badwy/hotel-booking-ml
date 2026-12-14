"""Untuned (baseline) classification models."""
import time

from .evaluate import cross_validate_pipeline
from .pipeline import build_classification_pipeline


def build_baseline(model_name: str = "logistic", cls_cfg: dict | None = None, seed: int = 42):
    """Build an untuned baseline pipeline (e.g., LogisticRegression with C=1.0, l2)."""
    return build_classification_pipeline(model_name=model_name, cls_cfg=cls_cfg, seed=seed)


def run_baseline(
    model_name: str,
    X_train,
    y_train,
    cls_cfg: dict | None = None,
    n_splits: int = 5,
    seed: int = 42,
    n_jobs: int = 1,
):
    """Cross-validate on dev data and fit the untuned baseline on all dev rows."""
    pipe = build_baseline(model_name=model_name, cls_cfg=cls_cfg, seed=seed)
    cv_scores = cross_validate_pipeline(pipe, X_train, y_train, n_splits=n_splits, seed=seed, n_jobs=n_jobs)
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    return pipe, cv_scores, fit_time
