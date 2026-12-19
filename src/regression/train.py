"""Task A (Regression) training workflows: Baselines, Hyperparameter Tuning, and PCA."""
import json
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import RandomizedSearchCV

from src.artifacts.saver import save_artifact
from src.preprocessing.regression_preprocessing import build_regression_preprocessor
from src.regression import plots
from src.regression.data import load_regression_data
from src.regression.evaluate import (
    RESULT_COLUMNS,
    cross_validate_pipeline,
    cv_predictions,
    make_cv,
    upsert_results_csv,
)
from src.regression.pipeline import (
    MODELS,
    build_pca_regression_pipeline,
    build_regression_pipeline,
)
from src.utils.config import (
    load_config,
    load_regression_config,
    load_tuning_config,
    resolve,
)


def _models_to_run(model: str) -> list[str]:
    if model in ("all", "baseline"):
        return list(MODELS.keys())
    if model not in MODELS:
        raise ValueError(f"Unknown regression model '{model}'. Available: {sorted(MODELS)}")
    return [model]


def run(model: str = "all", n_jobs: int = 1, make_plots: bool = True):
    """Evaluate baseline (untuned) regression models via 5-fold CV on DEV data."""
    cfg, reg_cfg = load_config(), load_regression_config()
    seed, n_splits = cfg["project"]["seed"], cfg["cv"]["n_splits"]
    out_dir = resolve(cfg["paths"]["outputs_dir"]) / "regression"
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y, report = load_regression_data("dev", cfg=cfg, reg_cfg=reg_cfg)
    print(f"[data] dev rows: {report}")
    (out_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if make_plots:
        plots.plot_adr_distribution(y, out_dir / "adr_distribution.png")
        for col in ["ArrivalDateMonth", "ReservedRoomType", "MarketSegment"]:
            plots.plot_adr_by_category(X, y, col, out_dir / f"adr_by_{col}.png")

    rows, fitted = [], {}
    for name in _models_to_run(model):
        print(f"[cv] {name} ...")
        pipe = build_regression_pipeline(name, reg_cfg, seed=seed)
        t0 = time.perf_counter()
        scores = cross_validate_pipeline(pipe, X, y, n_splits, seed, n_jobs)
        print(
            f"     MAE={scores['cv_mae_mean']:.2f}  RMSE={scores['cv_rmse_mean']:.2f}  "
            f"R2={scores['cv_r2_mean']:.3f}  ({time.perf_counter() - t0:.1f}s total)"
        )
        rows.append({
            "task": "regression", "model": name, "config": "baseline",
            "representation": "original", "n_train": len(X), "params": "{}", **scores,
        })
        fitted[name] = pipe

    new_df = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    results = upsert_results_csv(out_dir / "baseline_results.csv", new_df)
    upsert_results_csv(out_dir / "all_results.csv", new_df)
    print(f"[out] {out_dir / 'baseline_results.csv'}")

    for name, pipe in fitted.items():
        pipe.fit(X, y)
        row = new_df.loc[new_df.model == name].iloc[0].to_dict()
        save_artifact(
            pipe, "regression", f"{name}_baseline",
            metadata={"input_columns": list(X.columns), "seed": seed,
                      "cv_metrics": {k: v for k, v in row.items() if k.startswith("cv_")}},
            cfg=cfg,
        )

    if make_plots and not new_df.empty:
        best = new_df.sort_values("cv_rmse_mean").iloc[0].model
        pred = cv_predictions(fitted[best], X, y, n_splits, seed, n_jobs)
        plots.plot_pred_vs_actual(y, pred, out_dir / f"pred_vs_actual_{best}.png")
        plots.plot_residuals(y, pred, out_dir / f"residuals_{best}.png")
    return results


def run_tuning(model: str = "all", n_jobs: int = 1, n_iter_override: int | None = None):
    """Hyperparameter tuning via RandomizedSearchCV on DEV data only."""
    cfg, reg_cfg, tune_cfg = load_config(), load_regression_config(), load_tuning_config()
    seed, n_splits = cfg["project"]["seed"], cfg["cv"]["n_splits"]
    out_dir = resolve(cfg["paths"]["outputs_dir"]) / "regression"
    out_dir.mkdir(parents=True, exist_ok=True)

    scoring = tune_cfg["regression"].get("scoring", "neg_mean_absolute_error")
    default_n_iter = tune_cfg["regression"].get("n_iter", 10)
    X, y, _ = load_regression_data("dev", cfg=cfg, reg_cfg=reg_cfg)
    cv = make_cv(n_splits, seed)

    rows = []
    for name in _models_to_run(model):
        model_cfg = tune_cfg["regression"]["models"][name]
        param_dist = model_cfg["param_distributions"]
        n_iter = n_iter_override or model_cfg.get("n_iter", default_n_iter)
        search_jobs = 1 if name in ("random_forest", "xgboost") else n_jobs

        print(f"[tune] {name} (RandomizedSearchCV, n_iter={n_iter}, scoring={scoring}) ...")
        base_pipe = build_regression_pipeline(name, reg_cfg, seed=seed)
        param_grid = {f"regressor__{k}": v for k, v in param_dist.items()} if hasattr(base_pipe, "regressor") else param_dist

        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=base_pipe, param_distributions=param_grid,
            n_iter=n_iter, scoring=scoring, cv=cv, random_state=seed,
            n_jobs=search_jobs, refit=False,
        )
        search.fit(X, y)
        best_params = {
            (k.split("__", 1)[1] if "__" in k else k): v
            for k, v in search.best_params_.items()
        }
        print(f"       best_params={best_params} ({time.perf_counter() - t0:.1f}s)")

        best_pipe = build_regression_pipeline(name, reg_cfg, seed=seed, params=best_params)
        scores = cross_validate_pipeline(best_pipe, X, y, n_splits, seed, n_jobs=search_jobs)
        print(f"       CV MAE={scores['cv_mae_mean']:.2f}  RMSE={scores['cv_rmse_mean']:.2f}  R2={scores['cv_r2_mean']:.3f}")

        rows.append({
            "task": "regression", "model": name, "config": "tuned",
            "representation": "original", "n_train": len(X),
            "params": json.dumps(best_params, sort_keys=True), **scores,
        })

        best_pipe.fit(X, y)
        save_artifact(
            best_pipe, "regression", f"{name}_tuned",
            metadata={
                "input_columns": list(X.columns), "seed": seed,
                "best_params": best_params, "search_space": param_dist,
                "scoring": scoring, "n_iter": n_iter,
                "cv_metrics": {k: v for k, v in scores.items() if k.startswith("cv_")},
            },
            cfg=cfg,
        )

    new_df = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    results = upsert_results_csv(out_dir / "tuned_results.csv", new_df)
    upsert_results_csv(out_dir / "all_results.csv", new_df)
    print(f"[out] {out_dir / 'tuned_results.csv'}")
    return results


def run_pca_experiment(models: list[str] | None = None, variance_threshold: float = 0.99, n_jobs: int = 1):
    """Compare models with vs without PCA (fitted inside each CV fold)."""
    cfg, reg_cfg = load_config(), load_regression_config()
    seed, n_splits = cfg["project"]["seed"], cfg["cv"]["n_splits"]
    out_dir = resolve(cfg["paths"]["outputs_dir"]) / "regression"
    out_dir.mkdir(parents=True, exist_ok=True)

    models = models or ["ridge", "xgboost"]
    X, y, _ = load_regression_data("dev", cfg=cfg, reg_cfg=reg_cfg)

    X_proc = build_regression_preprocessor(reg_cfg, scale=True).fit_transform(X)
    full_pca = PCA(random_state=seed).fit(X_proc)
    cum_var = np.cumsum(full_pca.explained_variance_ratio_)
    n_comp_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n_comp_95 = int(np.searchsorted(cum_var, 0.95) + 1)
    n_comp_99 = int(np.searchsorted(cum_var, 0.99) + 1)

    (out_dir / "pca_variance_summary.json").write_text(json.dumps({
        "n_original_features": int(X_proc.shape[1]),
        "variance_threshold": variance_threshold,
        "n_components_90pct": n_comp_90,
        "n_components_95pct": n_comp_95,
        "n_components_99pct": n_comp_99,
        "top_10_explained_variance_ratio": [float(v) for v in full_pca.explained_variance_ratio_[:10]],
    }, indent=2), encoding="utf-8")
    plots.plot_pca_variance(cum_var, n_comp_90, n_comp_95, out_dir / "pca_explained_variance.png")

    rows = []
    for name in models:
        print(f"[pca-cv] {name} (PCA variance={variance_threshold}) ...")
        pipe = build_pca_regression_pipeline(name, reg_cfg, n_components=variance_threshold, seed=seed)
        scores = cross_validate_pipeline(pipe, X, y, n_splits, seed, n_jobs=n_jobs)
        print(f"         MAE={scores['cv_mae_mean']:.2f}  RMSE={scores['cv_rmse_mean']:.2f}  R2={scores['cv_r2_mean']:.3f}")
        rep = f"pca_{int(variance_threshold * 100)}"
        pipe.fit(X, y)
        save_artifact(
            pipe, "regression", f"{name}_pca{int(variance_threshold * 100)}",
            metadata={"input_columns": list(X.columns), "seed": seed,
                      "representation": rep,
                      "pca_variance_threshold": variance_threshold,
                      "cv_metrics": scores},
            cfg=cfg,
        )
        rows.append({
            "task": "regression", "model": name, "config": "baseline",
            "representation": rep,
            "n_train": len(X), "params": json.dumps({"pca_n_components": variance_threshold}),
            **scores,
        })

    new_df = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    results = upsert_results_csv(out_dir / "pca_results.csv", new_df)
    upsert_results_csv(out_dir / "all_results.csv", new_df)
    print(f"[out] {out_dir / 'pca_results.csv'}")
    return results
