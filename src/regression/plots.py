"""Figures for Task A -> outputs/regression/"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_adr_distribution(y: pd.Series, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(y, bins=60)
    ax[0].set(title="ADR (raw, after cleaning)", xlabel="ADR", ylabel="bookings")
    ax[1].hist(np.log1p(y), bins=60)
    ax[1].set(title="log1p(ADR)", xlabel="log1p(ADR)")
    _save(fig, path)


def plot_adr_by_category(X: pd.DataFrame, y: pd.Series, column: str, path, order=None):
    data = pd.concat([X[column].astype(str), y], axis=1)
    cats = order or sorted(data[column].unique())
    groups = [data.loc[data[column] == c, y.name].values for c in cats]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot(groups, tick_labels=cats, showfliers=False)
    ax.set(title=f"ADR by {column}", ylabel="ADR")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, path)


def plot_pred_vs_actual(y_true, y_pred, path, title="Predicted vs actual ADR"):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, y_pred, s=4, alpha=0.3)
    lim = [0, float(max(y_true.max(), y_pred.max()))]
    ax.plot(lim, lim, "r--", linewidth=1)
    ax.set(title=title, xlabel="actual ADR", ylabel="predicted ADR")
    _save(fig, path)


def plot_residuals(y_true, y_pred, path):
    resid = y_true - y_pred
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(resid, bins=80)
    ax[0].set(title="Residuals (actual - predicted)", xlabel="residual")
    ax[1].scatter(y_pred, resid, s=4, alpha=0.3)
    ax[1].axhline(0, color="r", linewidth=1)
    ax[1].set(title="Residuals vs predicted", xlabel="predicted ADR", ylabel="residual")
    _save(fig, path)


def plot_model_comparison(df: pd.DataFrame, path):
    """Bar chart comparing CV MAE across models (baseline vs tuned vs PCA)."""
    sub = df.copy()
    sub["label"] = sub["model"] + " (" + sub["config"] + ", " + sub["representation"] + ")"
    sub = sub.sort_values("cv_mae_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(4, 0.5 * len(sub))))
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
    _save(fig, path)


def plot_pca_variance(cum_var: np.ndarray, n_comp_90: int, n_comp_95: int, path):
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
    _save(fig, path)
