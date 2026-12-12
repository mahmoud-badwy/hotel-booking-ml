"""Hyperparameter tuning for Task A (Regression) using RandomizedSearchCV on DEV data only."""
import json
import time

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

from src.artifacts.saver import save_artifact
from src.regression.data import load_regression_data
from src.regression.evaluate import (
    RESULT_COLUMNS,
    cross_validate_pipeline,
    make_cv,
    upsert_results_csv,
)
from src.regression.pipeline import build_regression_pipeline
from src.utils.config import (
    load_config,
    load_regression_config,
    load_tuning_config,
    resolve,
)


def _strip_model_prefix(best_params: dict) -> dict:
    """Convert {'model__alpha': 1.0} -> {'alpha': 1.0}."""
    cleaned = {}
    for k, v in best_params.items():
        key = k.split("__", 1)[1] if "__" in k else k
        cleaned[key] = v
    return cleaned


def _tune_models_list(model: str, tune_cfg: dict) -> list[str]:
    available = list(tune_cfg["regression"]["models"].keys())
    if model == "all":
        return available
    if model not in available:
        raise ValueError(f"No tuning search space for '{model}'. Available: {available}")
    return [model]


def run_tuning(model: str = "all", n_jobs: int = 1, n_iter_override: int | None = None):
    cfg = load_config()
    reg_cfg = load_regression_config()
    tune_cfg = load_tuning_config()

    seed = cfg["project"]["seed"]
    n_splits = cfg["cv"]["n_splits"]
    out_dir = resolve(cfg["paths"]["outputs_dir"]) / "regression"
    out_dir.mkdir(parents=True, exist_ok=True)

    scoring = tune_cfg["regression"].get("scoring", "neg_mean_absolute_error")
    default_n_iter = tune_cfg["regression"].get("n_iter", 15)

    X, y, _ = load_regression_data("dev", cfg=cfg, reg_cfg=reg_cfg)
    cv = make_cv(n_splits, seed)

    rows = []
    for name in _tune_models_list(model, tune_cfg):
        model_tune_cfg = tune_cfg["regression"]["models"][name]
        param_dist = model_tune_cfg["param_distributions"]
        n_iter = n_iter_override or model_tune_cfg.get("n_iter", default_n_iter)

        # Avoid nested parallelism when tree/knn models already use n_jobs=-1
        search_jobs = 1 if name in ("random_forest", "xgboost", "knn") else n_jobs

        print(f"[tune] {name} (RandomizedSearchCV, n_iter={n_iter}, scoring={scoring}) ...")
        base_pipe = build_regression_pipeline(name, reg_cfg, seed=seed)

        # If TransformedTargetRegressor wraps the pipeline, prefix params with regressor__
        if hasattr(base_pipe, "regressor"):
            param_grid = {f"regressor__{k}": v for k, v in param_dist.items()}
        else:
            param_grid = param_dist

        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            random_state=seed,
            n_jobs=search_jobs,
            refit=False,
        )
        search.fit(X, y)
        search_time = time.perf_counter() - t0

        best_params = _strip_model_prefix(search.best_params_)
        print(f"       best_params={best_params} (search took {search_time:.1f}s)")

        # Evaluate best configuration with the exact same CV protocol as baselines
        best_pipe = build_regression_pipeline(name, reg_cfg, seed=seed, params=best_params)
        scores = cross_validate_pipeline(best_pipe, X, y, n_splits, seed, n_jobs=search_jobs)
        print(
            f"       CV MAE={scores['cv_mae_mean']:.2f}  RMSE={scores['cv_rmse_mean']:.2f}  "
            f"R2={scores['cv_r2_mean']:.3f}"
        )

        rows.append(
            {
                "task": "regression",
                "model": name,
                "config": "tuned",
                "representation": "original",
                "n_train": len(X),
                "params": json.dumps(best_params, sort_keys=True),
                **scores,
            }
        )

        # Fit on all dev data and save tuned artifact (never touches test)
        best_pipe.fit(X, y)
        save_artifact(
            best_pipe,
            "regression",
            f"{name}_tuned",
            metadata={
                "input_columns": list(X.columns),
                "seed": seed,
                "best_params": best_params,
                "search_space": param_dist,
                "scoring": scoring,
                "n_iter": n_iter,
                "cv_metrics": {k: v for k, v in scores.items() if k.startswith("cv_")},
            },
            cfg=cfg,
        )

    new_df = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    results = upsert_results_csv(out_dir / "tuned_results.csv", new_df)
    upsert_results_csv(out_dir / "all_results.csv", new_df)
    print(f"[out] {out_dir / 'tuned_results.csv'}")
    return results
