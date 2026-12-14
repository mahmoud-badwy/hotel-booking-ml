"""Hyperparameter tuning for Task B (classification).

Logistic Regression uses Optuna (TPE sampler, log-uniform C in [1e-3, 1e2],
penalty in {l1, l2}, class_weight in {None, balanced}) from hotel-booking-ml.
Tree models use GridSearchCV over the grids defined in configs/classification.yaml.
"""
import time

import optuna
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from src.features.classification_features import add_classification_features
from src.preprocessing.classification_preprocessing import build_classification_column_transformer
from .evaluate import SCORING, cross_validate_pipeline, make_cv
from .models import build_tuned_logistic_classifier
from .pipeline import build_classification_pipeline


def tune_logistic(
    X_train,
    y_train,
    cls_cfg: dict | None = None,
    n_trials: int | None = None,
    n_splits: int = 5,
    seed: int = 42,
    metric: str | None = None,
    n_jobs: int = 1,
) -> dict:
    """Optuna tuning for Logistic Regression on DEV data only."""
    tuning_cfg = (cls_cfg or {}).get("tuning", {})
    log_cfg = tuning_cfg.get("logistic", {})
    c_cfg = log_cfg.get("C", {})

    c_low = float(c_cfg.get("low", 1e-3))
    c_high = float(c_cfg.get("high", 1e2))
    penalties = list(log_cfg.get("penalty", ["l1", "l2"]))
    class_weights = list(log_cfg.get("class_weight", [None, "balanced"]))
    n_trials = n_trials or int(tuning_cfg.get("n_trials", 30))
    metric = metric or tuning_cfg.get("metric", "f1")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = make_cv(n_splits=n_splits, seed=seed)
    # Pre-apply stateless row engineering once so CV only repeats stateful preprocessing inside folds.
    X_feats = add_classification_features(X_train)

    def objective(trial):
        t_trial = time.perf_counter()
        params = {
            "penalty": trial.suggest_categorical("penalty", penalties),
            "C": trial.suggest_float("C", c_low, c_high, log=True),
            "class_weight": trial.suggest_categorical("class_weight", class_weights),
        }
        pipe = Pipeline([
            ("columns", build_classification_column_transformer(cls_cfg, scale=True)),
            ("model", build_tuned_logistic_classifier(params, seed=seed)),
        ])
        score = float(cross_val_score(pipe, X_feats, y_train, cv=cv, scoring=metric, n_jobs=n_jobs).mean())
        print(
            f"       trial {trial.number + 1}/{n_trials}: {metric}={score:.4f} "
            f"({params['penalty']}, C={params['C']:.4g}, cw={params['class_weight']}) "
            f"[{time.perf_counter() - t_trial:.1f}s]",
            flush=True,
        )
        return score

    t0 = time.perf_counter()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    tune_time = time.perf_counter() - t0

    best_params = dict(study.best_params)
    tuned_pipe = build_classification_pipeline(
        model_name="logistic",
        cls_cfg=cls_cfg,
        seed=seed,
        classifier=build_tuned_logistic_classifier(best_params, seed=seed),
    )
    tuned_cv = cross_validate_pipeline(tuned_pipe, X_train, y_train, n_splits=n_splits, seed=seed, n_jobs=n_jobs)
    t0 = time.perf_counter()
    tuned_pipe.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    return {
        "model": "logistic",
        "best_params": best_params,
        "best_score": float(study.best_value),
        "metric": metric,
        "n_trials": n_trials,
        "tuning_time_s": tune_time,
        "fit_time_s": fit_time,
        "cv_scores": tuned_cv,
        "fitted_pipeline": tuned_pipe,
        "trials_df": study.trials_dataframe(),
        "search_space": {
            "C": f"loguniform[{c_low},{c_high}]",
            "penalty": penalties,
            "class_weight": class_weights,
            "solver": log_cfg.get("solver", "liblinear"),
        },
    }


def tune_grid_model(
    model_name: str,
    X_train,
    y_train,
    cls_cfg: dict | None = None,
    n_splits: int = 5,
    seed: int = 42,
    metric: str | None = None,
    n_jobs: int = 1,
) -> dict:
    """GridSearchCV tuning for decision_tree and random_forest on DEV data only."""
    tuning_cfg = (cls_cfg or {}).get("tuning", {})
    metric = metric or tuning_cfg.get("metric", "f1")
    raw_grid = tuning_cfg.get(model_name)
    if not raw_grid:
        default_grids = {
            "random_forest": {
                "n_estimators": [50, 100],
                "max_depth": [None, 8],
                "class_weight": [None, "balanced"],
            },
            "decision_tree": {
                "max_depth": [None, 4, 8],
                "min_samples_leaf": [1, 10],
                "class_weight": [None, "balanced"],
            },
        }
        raw_grid = default_grids[model_name]

    param_grid = {f"model__{k}": v for k, v in raw_grid.items()}
    pipe = build_classification_pipeline(model_name=model_name, cls_cfg=cls_cfg, seed=seed)
    search = GridSearchCV(
        pipe,
        param_grid,
        scoring=SCORING,
        refit=metric,
        cv=make_cv(n_splits=n_splits, seed=seed),
        n_jobs=n_jobs,
        verbose=1,
        error_score="raise",
    )

    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    tune_time = time.perf_counter() - t0

    idx = search.best_index_
    res = search.cv_results_
    cv_scores = {}
    for key in SCORING:
        cv_scores[f"cv_{key}_mean"] = float(res[f"mean_test_{key}"][idx])
        cv_scores[f"cv_{key}_std"] = float(res[f"std_test_{key}"][idx])
    cv_scores["fit_time_s"] = float(res["mean_fit_time"][idx])

    best_params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    return {
        "model": model_name,
        "best_params": best_params,
        "best_score": float(search.best_score_),
        "metric": metric,
        "n_trials": len(res["params"]),
        "tuning_time_s": tune_time,
        "fit_time_s": float(search.refit_time_),
        "cv_scores": cv_scores,
        "fitted_pipeline": search.best_estimator_,
        "trials_df": pd.DataFrame(res),
        "search_space": raw_grid,
    }


def tune_model(
    model_name: str,
    X_train,
    y_train,
    cls_cfg: dict | None = None,
    n_trials: int | None = None,
    n_splits: int = 5,
    seed: int = 42,
    metric: str | None = None,
    n_jobs: int = 1,
) -> dict:
    """Unified tuning entrypoint for all classification model families."""
    if model_name == "logistic":
        return tune_logistic(
            X_train, y_train, cls_cfg=cls_cfg, n_trials=n_trials,
            n_splits=n_splits, seed=seed, metric=metric, n_jobs=n_jobs,
        )
    if model_name in ("random_forest", "decision_tree"):
        return tune_grid_model(
            model_name, X_train, y_train, cls_cfg=cls_cfg,
            n_splits=n_splits, seed=seed, metric=metric, n_jobs=n_jobs,
        )
    raise ValueError(f"Tuning is not supported for '{model_name}'.")
