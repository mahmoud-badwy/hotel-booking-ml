"""Model comparison, selection, and one-time final test evaluation for Task A."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.artifacts.loader import load_artifact
from src.artifacts.saver import save_artifact
from src.regression import plots
from src.regression.data import load_regression_data
from src.regression.evaluate import regression_metrics, upsert_results_csv
from src.regression.pipeline import build_regression_pipeline
from src.utils.config import load_config, load_regression_config, resolve


def plot_model_comparison(df: pd.DataFrame, path):
    """Bar chart comparing CV MAE across models (baseline vs tuned vs PCA)."""
    sub = df[df["model"] != "dummy"].copy()
    sub["label"] = sub["model"] + " (" + sub["config"] + ", " + sub["representation"] + ")"
    sub = sub.sort_values("cv_mae_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(sub))))
    colors = [
        "#2b8cbe" if c == "tuned" else ("#74a9cf" if r == "original" else "#a6bddb")
        for c, r in zip(sub["config"], sub["representation"])
    ]
    ax.barh(sub["label"], sub["cv_mae_mean"], xerr=sub["cv_mae_std"], color=colors, capsize=3)
    ax.invert_yaxis()
    ax.set(
        title="Task A (ADR Regression) - 5-Fold CV MAE Comparison (Lower is Better)",
        xlabel="CV MAE (Euros / night)",
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_final_evaluation():
    cfg = load_config()
    reg_cfg = load_regression_config()
    seed = cfg["project"]["seed"]
    out_dir = resolve(cfg["paths"]["outputs_dir"]) / "regression"
    all_path = out_dir / "all_results.csv"
    if not all_path.exists():
        raise FileNotFoundError(f"Run baseline/tuning first; missing {all_path}")

    df = pd.read_csv(all_path)
    candidates = df[(df["model"] != "dummy") & (df["representation"] == "original")].copy()
    if candidates.empty:
        raise ValueError("No non-dummy original-representation models found in all_results.csv")

    # Selection criterion: lowest mean CV MAE on dev (docs/model_selection.md)
    best_row = candidates.sort_values("cv_mae_mean", ascending=True).iloc[0]
    best_model = str(best_row["model"])
    best_config = str(best_row["config"])
    best_params = json.loads(best_row["params"]) if pd.notna(best_row["params"]) else {}

    print(
        f"[select] Winner: {best_model} ({best_config}) | "
        f"CV MAE={best_row['cv_mae_mean']:.3f} | CV RMSE={best_row['cv_rmse_mean']:.3f} | "
        f"CV R2={best_row['cv_r2_mean']:.4f}"
    )

    # Load existing artifact if available, else fit on dev
    artifact_name = f"{best_model}_{best_config}"
    try:
        pipe, _ = load_artifact("regression", artifact_name, cfg=cfg)
    except FileNotFoundError:
        X_dev, y_dev, _ = load_regression_data("dev", cfg=cfg, reg_cfg=reg_cfg)
        pipe = build_regression_pipeline(best_model, reg_cfg, seed=seed, params=best_params)
        pipe.fit(X_dev, y_dev)

    # One-time locked test evaluation
    X_test, y_test, test_report = load_regression_data(
        "test", allow_test=True, cfg=cfg, reg_cfg=reg_cfg
    )
    y_pred = pd.Series(pipe.predict(X_test), index=y_test.index, name="pred")
    test_metrics = regression_metrics(y_test, y_pred)
    print(
        f"[test]   n={len(X_test)} | MAE={test_metrics['mae']:.3f} | "
        f"RMSE={test_metrics['rmse']:.3f} | R2={test_metrics['r2']:.4f}"
    )

    # Save final_model artifact for inference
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

    # Update all_results.csv with test metrics for the selected model
    updated_row = best_row.to_dict()
    updated_row["test_mae"] = test_metrics["mae"]
    updated_row["test_mse"] = test_metrics["mse"]
    updated_row["test_rmse"] = test_metrics["rmse"]
    updated_row["test_r2"] = test_metrics["r2"]
    upsert_results_csv(all_path, pd.DataFrame([updated_row]))

    # Save final summary & plots
    final_summary = pd.DataFrame(
        [
            {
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
            }
        ]
    )
    final_summary.to_csv(out_dir / "final_test_results.csv", index=False)

    plot_model_comparison(pd.read_csv(all_path), out_dir / "model_comparison.png")
    plots.plot_pred_vs_actual(
        y_test,
        y_pred,
        out_dir / "pred_vs_actual_final.png",
        title=f"Predicted vs Actual ADR - Test Set ({best_model} {best_config})",
    )
    plots.plot_residuals(y_test, y_pred, out_dir / "residuals_final.png")
    return final_summary
