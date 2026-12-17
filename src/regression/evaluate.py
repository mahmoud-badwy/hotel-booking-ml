"""Evaluation, model comparison, and one-time final test evaluation for Task A."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_validate

from src.artifacts.loader import load_artifact
from src.artifacts.saver import save_artifact
from src.regression import plots
from src.regression.data import load_regression_data
from src.regression.pipeline import build_regression_pipeline
from src.utils.config import load_config, load_regression_config, resolve

SCORING = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

RESULT_COLUMNS = [
    "task", "model", "config", "representation", "n_train", "params",
    "cv_mae_mean", "cv_mae_std", "cv_mse_mean", "cv_mse_std",
    "cv_rmse_mean", "cv_rmse_std", "cv_r2_mean", "cv_r2_std",
    "fit_time_s",
    "test_mae", "test_mse", "test_rmse", "test_r2",
]


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(y_true, y_pred),
    }


def make_cv(n_splits: int, seed: int) -> KFold:
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cross_validate_pipeline(pipe, X, y, n_splits=5, seed=42, n_jobs=1) -> dict:
    """K-fold CV on DEV data; preprocessing is re-fitted inside every fold."""
    res = cross_validate(
        pipe, X, y, cv=make_cv(n_splits, seed), scoring=SCORING,
        n_jobs=n_jobs, return_train_score=False,
    )
    summary = {}
    for key in SCORING:
        vals = res[f"test_{key}"]
        vals = -vals if key in ("mae", "mse", "rmse") else vals
        summary[f"cv_{key}_mean"] = float(np.mean(vals))
        summary[f"cv_{key}_std"] = float(np.std(vals))
    summary["fit_time_s"] = float(np.mean(res["fit_time"]))
    return summary


def cv_predictions(pipe, X, y, n_splits=5, seed=42, n_jobs=1) -> pd.Series:
    pred = cross_val_predict(pipe, X, y, cv=make_cv(n_splits, seed), n_jobs=n_jobs)
    return pd.Series(pred, index=y.index, name="pred")


def upsert_results_csv(path, new_rows: pd.DataFrame, key_cols=("task", "model", "config", "representation")) -> pd.DataFrame:
    """Merge new_rows into an existing results CSV by key_cols."""
    new_df = new_rows.reindex(columns=RESULT_COLUMNS)
    if path.exists():
        old_df = pd.read_csv(path).reindex(columns=RESULT_COLUMNS)
        keys = set(new_df[list(key_cols)].itertuples(index=False, name=None))
        keep_mask = ~old_df[list(key_cols)].apply(tuple, axis=1).isin(keys)
        combined = pd.concat([old_df[keep_mask], new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(path, index=False)
    return combined


def run_final_evaluation():
    """Select best model by lowest CV MAE on dev and evaluate ONCE on the locked test set."""
    cfg = load_config()
    reg_cfg = load_regression_config()
    seed = cfg["project"]["seed"]
    out_dir = resolve(cfg["paths"]["outputs_dir"]) / "regression"
    all_path = out_dir / "all_results.csv"
    if not all_path.exists():
        raise FileNotFoundError(f"Run baseline/tuning first; missing {all_path}")

    df = pd.read_csv(all_path)
    candidates = df[df["representation"] == "original"].copy()
    if candidates.empty:
        raise ValueError("No original-representation models found in all_results.csv")

    best_row = candidates.sort_values("cv_mae_mean", ascending=True).iloc[0]
    best_model = str(best_row["model"])
    best_config = str(best_row["config"])
    best_params = json.loads(best_row["params"]) if pd.notna(best_row["params"]) else {}

    print(
        f"[select] Winner: {best_model} ({best_config}) | "
        f"CV MAE={best_row['cv_mae_mean']:.3f} | CV RMSE={best_row['cv_rmse_mean']:.3f} | "
        f"CV R2={best_row['cv_r2_mean']:.4f}"
    )

    try:
        pipe, _ = load_artifact("regression", f"{best_model}_{best_config}", cfg=cfg)
    except FileNotFoundError:
        X_dev, y_dev, _ = load_regression_data("dev", cfg=cfg, reg_cfg=reg_cfg)
        pipe = build_regression_pipeline(best_model, reg_cfg, seed=seed, params=best_params)
        pipe.fit(X_dev, y_dev)

    X_test, y_test, test_report = load_regression_data(
        "test", allow_test=True, cfg=cfg, reg_cfg=reg_cfg
    )
    y_pred = pd.Series(pipe.predict(X_test), index=y_test.index, name="pred")
    test_metrics = regression_metrics(y_test, y_pred)
    print(
        f"[test]   n={len(X_test)} | MAE={test_metrics['mae']:.3f} | "
        f"RMSE={test_metrics['rmse']:.3f} | R2={test_metrics['r2']:.4f}"
    )

    save_artifact(
        pipe,
        "regression",
        "final_model",
        metadata={
            "selected_model": best_model,
            "selected_config": best_config,
            "params": best_params,
            "input_columns": list(X_test.columns),
            "seed": seed,
            "cv_mae_mean": float(best_row["cv_mae_mean"]),
            "cv_rmse_mean": float(best_row["cv_rmse_mean"]),
            "cv_r2_mean": float(best_row["cv_r2_mean"]),
            "test_metrics": test_metrics,
            "test_cleaning_report": test_report,
        },
        cfg=cfg,
    )

    updated_row = best_row.to_dict()
    updated_row.update({
        "test_mae": test_metrics["mae"],
        "test_mse": test_metrics["mse"],
        "test_rmse": test_metrics["rmse"],
        "test_r2": test_metrics["r2"],
    })
    upsert_results_csv(all_path, pd.DataFrame([updated_row]))

    final_summary = pd.DataFrame([{
        "selected_model": best_model,
        "config": best_config,
        "params": json.dumps(best_params, sort_keys=True),
        "cv_mae_mean": best_row["cv_mae_mean"],
        "cv_rmse_mean": best_row["cv_rmse_mean"],
        "cv_r2_mean": best_row["cv_r2_mean"],
        "n_test": len(X_test),
        "test_mae": test_metrics["mae"],
        "test_mse": test_metrics["mse"],
        "test_rmse": test_metrics["rmse"],
        "test_r2": test_metrics["r2"],
    }])
    final_summary.to_csv(out_dir / "final_test_results.csv", index=False)

    plots.plot_model_comparison(pd.read_csv(all_path), out_dir / "model_comparison.png")
    plots.plot_pred_vs_actual(
        y_test, y_pred, out_dir / "pred_vs_actual_final.png",
        title=f"Predicted vs Actual ADR - Test Set ({best_model} {best_config})",
    )
    plots.plot_residuals(y_test, y_pred, out_dir / "residuals_final.png")
    return final_summary
