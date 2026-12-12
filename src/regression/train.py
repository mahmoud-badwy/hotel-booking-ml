"""Milestone-1 workflow for Task A: baselines evaluated with CV on DEV data only."""
import json
import time

import pandas as pd

from src.artifacts.saver import save_artifact
from src.regression.data import load_regression_data
from src.regression.evaluate import (
    RESULT_COLUMNS,
    cross_validate_pipeline,
    cv_predictions,
    upsert_results_csv,
)
from src.regression.models import MODELS
from src.regression.pipeline import build_regression_pipeline
from src.regression import plots
from src.utils.config import load_config, load_regression_config, resolve


def _models_to_run(model: str, reg_cfg: dict):
    if model == "baseline":
        return list(reg_cfg["baseline_models"])
    if model == "all":
        names = ["dummy", "linear", "ridge", "random_forest", "knn", "mlp"]
        try:
            import xgboost  # noqa: F401
            names.append("xgboost")
        except ImportError:
            print("[info] xgboost not installed -> skipped")
        return names
    return [model]


def run(model: str = "baseline", n_jobs: int = 1, make_plots: bool = True):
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
    for name in _models_to_run(model, reg_cfg):
        print(f"[cv] {name} ...")
        pipe = build_regression_pipeline(name, reg_cfg, seed=seed)
        t0 = time.perf_counter()
        scores = cross_validate_pipeline(pipe, X, y, n_splits, seed, n_jobs)
        print(f"     MAE={scores['cv_mae_mean']:.2f}  RMSE={scores['cv_rmse_mean']:.2f}  "
              f"R2={scores['cv_r2_mean']:.3f}  ({time.perf_counter() - t0:.1f}s total)")
        rows.append({
            "task": "regression", "model": name, "config": "baseline",
            "representation": "original", "n_train": len(X), "params": "{}", **scores,
        })
        fitted[name] = pipe

    new_df = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    results = upsert_results_csv(out_dir / "baseline_results.csv", new_df)
    upsert_results_csv(out_dir / "all_results.csv", new_df)
    print(f"[out] {out_dir / 'baseline_results.csv'}")

    # fit the models on ALL dev data and save them as artifacts (never touches test)
    for name, pipe in fitted.items():
        if name == "dummy":
            continue
        pipe.fit(X, y)
        row = results.loc[results.model == name].iloc[0].to_dict()
        save_artifact(
            pipe, "regression", f"{name}_baseline",
            metadata={"input_columns": list(X.columns), "seed": seed,
                      "cv_metrics": {k: v for k, v in row.items() if k.startswith("cv_")}},
            cfg=cfg,
        )

    # diagnostic plots for the best non-dummy model (out-of-fold predictions on dev)
    candidates = results[results.model != "dummy"]
    if make_plots and not candidates.empty:
        best = candidates.sort_values("cv_rmse_mean").iloc[0].model
        pred = cv_predictions(fitted[best], X, y, n_splits, seed, n_jobs)
        plots.plot_pred_vs_actual(y, pred, out_dir / f"pred_vs_actual_{best}.png")
        plots.plot_residuals(y, pred, out_dir / f"residuals_{best}.png")
    return results
