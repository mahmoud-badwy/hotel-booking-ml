"""Diagnostic and evaluation plots for Task B (classification)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def save_confusion_plot(pipe, X, y, path, title: str):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(
        pipe, X, y, ax=ax, cmap="Blues", values_format="d",
        display_labels=["Not canceled", "Canceled"],
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_roc_plot(pipes: dict, X, y, path, title: str = "ROC - test set"):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, pipe in pipes.items():
        RocCurveDisplay.from_estimator(pipe, X, y, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_pca_variance_plot(fitted_pipeline, X, out_dir):
    encoded = fitted_pipeline.named_steps["preprocessor"].transform(X)
    variance = PCA(svd_solver="full").fit(encoded).explained_variance_ratio_
    table = pd.DataFrame({
        "component": np.arange(1, len(variance) + 1),
        "explained_variance": variance,
        "cumulative_variance": np.cumsum(variance),
    })
    table.to_csv(out_dir / "pca_variance.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(table["component"], table["cumulative_variance"], color="#246785")
    ax.axhline(0.9, color="red", linestyle="--", label="90% variance")
    ax.set(xlabel="Components", ylabel="Cumulative development variance", title="PCA cumulative explained variance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "pca_variance.png", dpi=140)
    plt.close(fig)
    return table
