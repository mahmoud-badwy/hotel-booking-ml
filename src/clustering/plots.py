"""Figures for the unsupervised experiment, written without a notebook."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage

from src.clustering.data import NUMERIC
from src.clustering.experiments import ALGORITHMS


def input_distributions(features: pd.DataFrame, path):
    fig, axes = plt.subplots(1, len(NUMERIC), figsize=(16, 3.5))
    for ax, column in zip(axes, NUMERIC):
        ax.hist(features[column].dropna(), bins=35, color="#246f91")
        ax.set_title(column)
        ax.set_ylabel("Bookings")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def search_plot(search_table: pd.DataFrame, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, algorithm in zip(axes.flat, ALGORITHMS):
        subset = search_table[search_table.algorithm == algorithm]
        if algorithm == "dbscan":
            for min_samples, rows in subset.groupby("min_samples"):
                rows = rows.sort_values("eps")
                line, = ax.plot(rows.eps, rows.silhouette, marker=".", label=f"min_samples={int(min_samples)}")
                eligible = rows[rows.eligible]
                ax.scatter(eligible.eps, eligible.silhouette, s=13, color=line.get_color(),
                           edgecolors="black", linewidths=0.5)
            ax.set(title="DBSCAN (outlined points meet search criteria)",
                   xlabel="eps", ylabel="Silhouette (assigned bookings)")
            ax.legend(fontsize=7, ncol=2)
            continue
        grouping = (subset.get("linkage") if algorithm == "agglomerative"
                    else subset.get("covariance_type") if algorithm == "gmm"
                    else None)
        if grouping is None:
            ax.plot(subset.n_clusters, subset.silhouette, marker="o", label="K-Means")
        else:
            for kind in sorted(grouping.dropna().unique()):
                rows = subset[grouping == kind]
                ax.plot(rows.n_clusters, rows.silhouette, marker="o", label=kind)
        ax.set(title=algorithm, xlabel="Number of clusters", ylabel="Silhouette")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def pca_plots(pca, coordinates: np.ndarray, labels: np.ndarray, out):
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, marker=".")
    ax.axhline(0.9, linestyle="--", color="black", label="90% variance")
    ax.set(xlabel="Principal components", ylabel="Cumulative explained variance",
           ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pca_explained_variance.png", dpi=160)
    plt.close(fig)

    cluster_projection(pca, coordinates, labels, out / "clusters_pca.png",
                       "Selected clustering, PCA display only")


def cluster_projection(pca, coordinates: np.ndarray, labels: np.ndarray, path, title: str):
    """Display fitted labels on a common PCA sample; do not cluster in PCA space."""
    if len(coordinates) != len(labels):
        raise ValueError("PCA coordinates and cluster labels must align")

    fig, ax = plt.subplots(figsize=(8, 6))
    unique = np.unique(labels)
    if len(unique) > 20:
        assigned = labels >= 0
        ax.scatter(coordinates[assigned, 0], coordinates[assigned, 1], s=8,
                   alpha=0.45, c=labels[assigned], cmap="tab20")
        if (~assigned).any():
            ax.scatter(coordinates[~assigned, 0], coordinates[~assigned, 1], s=8,
                       alpha=0.45, color="black", label="Noise")
        ax.set_title(f"{title} ({len(unique) - int(-1 in unique)} groups; see profiles)")
    else:
        for cluster in unique:
            match = labels == cluster
            ax.scatter(coordinates[match, 0], coordinates[match, 1], s=8,
                       alpha=0.45, label="Noise" if cluster == -1 else f"Cluster {cluster}")
        ax.set_title(title)
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    if len(unique) <= 20 or (labels < 0).any():
        ax.legend(markerscale=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def hierarchy_dendrogram(values: np.ndarray, linkage_name: str, path):
    """Show a readable fixed subset; never claim this is the full 79k tree."""
    tree = linkage(values, method=linkage_name, metric="euclidean")
    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(tree, ax=ax, no_labels=True, color_threshold=None)
    ax.set(title=f"Hierarchical dendrogram ({len(values)} sampled bookings, {linkage_name})",
           xlabel="Sampled bookings", ylabel="Merge distance")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
