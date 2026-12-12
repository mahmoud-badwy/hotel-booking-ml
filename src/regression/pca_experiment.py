"""PCA dimensionality reduction experiment for Task A (Regression)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.preprocessing.regression_preprocessing import build_regression_preprocessor
from src.regression.data import load_regression_data
from src.regression.evaluate import (
    RESULT_COLUMNS,
    cross_validate_pipeline,
    upsert_results_csv,
)
from src.regression.models import get_model
from src.utils.config import load_config, load_regression_config, resolve


def build_pca_regression_pipeline(
    model_name: str,
    reg_cfg: dict,
    n_components: float | int = 0.95,
    seed: int = 42,
    params: dict | None = None,
) -> Pipeline:
    """Preprocessor (scaled) -> PCA -> Regressor. Fitted strictly inside each CV fold."""
    params = params or {}
    return Pipeline(
        [
            ("preprocessor", build_regression_preprocessor(reg_cfg, scale=True)),
            ("pca", PCA(n_components=n_components, random_state=seed)),
            ("model", get_model(model_name, seed=seed, **params)),
        ]
    )


def run_pca_experiment(
    models: list[str] | None = None,
    variance_threshold: float = 0.95,
    n_jobs: int = 1,
):
    cfg = load_config()
    reg_cfg = load_regression_config()
    seed = cfg["project"]["seed"]
    n_splits = cfg["cv"]["n_splits"]
    out_dir = resolve(cfg["paths"]["outputs_dir"]) / "regression"
    out_dir.mkdir(parents=True, exist_ok=True)

    models = models or ["ridge", "knn", "mlp"]
    X, y, _ = load_regression_data("dev", cfg=cfg, reg_cfg=reg_cfg)

    # 1) Inspect explained variance on dev set to justify retained components
    pre = build_regression_preprocessor(reg_cfg, scale=True)
    X_proc = pre.fit_transform(X)
    full_pca = PCA(random_state=seed).fit(X_proc)
    cum_var = np.cumsum(full_pca.explained_variance_ratio_)
    n_comp_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n_comp_95 = int(np.searchsorted(cum_var, 0.95) + 1)
    n_comp_99 = int(np.searchsorted(cum_var, 0.99) + 1)

    summary = {
        "n_original_features": int(X_proc.shape[1]),
        "variance_threshold": variance_threshold,
        "n_components_90pct": n_comp_90,
        "n_components_95pct": n_comp_95,
        "n_components_99pct": n_comp_99,
        "top_10_explained_variance_ratio": [float(v) for v in full_pca.explained_variance_ratio_[:10]],
    }
    (out_dir / "pca_variance_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[pca] original_dims={X_proc.shape[1]}, "
        f"90%={n_comp_90}, 95%={n_comp_95}, 99%={n_comp_99} components"
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(cum_var) + 1), cum_var, linewidth=2)
    ax.axhline(0.95, color="r", linestyle="--", linewidth=1, label=f"95% variance ({n_comp_95} comps)")
    ax.axhline(0.90, color="g", linestyle=":", linewidth=1, label=f"90% variance ({n_comp_90} comps)")
    ax.set(
        title="PCA Cumulative Explained Variance (Task A - Regression)",
        xlabel="Number of Principal Components",
        ylabel="Cumulative Explained Variance",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "pca_explained_variance.png", dpi=150)
    plt.close(fig)

    # 2) Compare models WITH PCA vs WITHOUT PCA (original) on identical 5-fold CV
    rows = []
    for name in models:
        print(f"[pca-cv] {name} (PCA variance={variance_threshold}) ...")
        pipe = build_pca_regression_pipeline(
            name, reg_cfg, n_components=variance_threshold, seed=seed
        )
        scores = cross_validate_pipeline(pipe, X, y, n_splits, seed, n_jobs=1 if name == "knn" else n_jobs)
        print(
            f"         MAE={scores['cv_mae_mean']:.2f}  RMSE={scores['cv_rmse_mean']:.2f}  "
            f"R2={scores['cv_r2_mean']:.3f}"
        )
        rows.append(
            {
                "task": "regression",
                "model": name,
                "config": "baseline",
                "representation": f"pca_{int(variance_threshold * 100)}",
                "n_train": len(X),
                "params": json.dumps({"pca_n_components": variance_threshold}),
                **scores,
            }
        )

    new_df = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    results = upsert_results_csv(out_dir / "pca_results.csv", new_df)
    upsert_results_csv(out_dir / "all_results.csv", new_df)
    print(f"[out] {out_dir / 'pca_results.csv'}")
    return results
