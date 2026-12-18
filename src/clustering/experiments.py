"""Clustering families, search spaces, and noise-aware scoring."""
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

ALGORITHMS = ("kmeans", "agglomerative", "gmm", "dbscan")
PREDICTIVE_ALGORITHMS = ("kmeans", "gmm")
BASELINES = {
    "kmeans": {"n_clusters": 4, "n_init": 10},
    "agglomerative": {"n_clusters": 4, "linkage": "ward"},
    "gmm": {"n_clusters": 4, "covariance_type": "diag"},
    "dbscan": {"eps": 0.5, "min_samples": 5},
}


def candidates(algorithm: str, k_values: list[int], dbscan_settings: dict | None = None):
    """Grid searched on one fixed, unlabeled booking subset."""
    if algorithm == "kmeans":
        return [{"n_clusters": k, "n_init": 10} for k in k_values]
    if algorithm == "agglomerative":
        return [{"n_clusters": k, "linkage": linkage}
                for linkage, k in product(("ward", "complete", "average"), k_values)]
    if algorithm == "gmm":
        return [{"n_clusters": k, "covariance_type": covariance}
                for covariance, k in product(("diag", "spherical"), k_values)]
    if algorithm == "dbscan":
        if dbscan_settings is None:
            raise ValueError("DBSCAN search requires its parameter grid and eligibility settings")
        return [{"eps": eps, "min_samples": min_samples} for eps, min_samples
                in product(dbscan_settings["eps_values"], dbscan_settings["min_samples_values"])]
    raise ValueError(f"Unknown clustering algorithm: {algorithm}")


def fit_model(algorithm: str, params: dict, values: np.ndarray, seed: int):
    """Fit one model and return its hard assignments and fitted estimator."""
    if algorithm == "dbscan":
        _, first, inverse, counts = np.unique(
            values, axis=0, return_index=True, return_inverse=True, return_counts=True
        )
        # Preserve discovery order and neighborhood counts for identical vectors.
        order = first.argsort()
        model = DBSCAN(**params)
        model.fit(values[first[order]], sample_weight=counts[order])
        labels = model.labels_[order.argsort()[inverse.reshape(-1)]]
        return model, labels

    k = params["n_clusters"]
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, n_init=params["n_init"],
                       random_state=seed, max_iter=300)
        labels = model.fit_predict(values)
    elif algorithm == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k, linkage=params["linkage"],
                                        metric="euclidean")
        labels = model.fit_predict(values)
    elif algorithm == "gmm":
        model = GaussianMixture(n_components=k,
                                covariance_type=params["covariance_type"],
                                reg_covar=1e-4, n_init=2, max_iter=150,
                                random_state=seed)
        labels = model.fit_predict(values)
    else:
        raise ValueError(f"Unknown clustering algorithm: {algorithm}")
    return model, labels


def internal_scores(values: np.ndarray, labels: np.ndarray,
                    silhouette_idx: np.ndarray) -> dict:
    """Exclude noise from the scores and report how many rows were assigned."""
    assigned = labels >= 0
    unique, counts = np.unique(labels[assigned], return_counts=True)
    scoring_idx = silhouette_idx[assigned[silhouette_idx]]
    sampled = labels[scoring_idx]
    silhouette = (float(silhouette_score(values[scoring_idx], sampled))
                  if 1 < len(np.unique(sampled)) < len(sampled) else np.nan)
    db = (float(davies_bouldin_score(values[assigned], labels[assigned]))
          if 1 < len(unique) < assigned.sum() else np.nan)
    return {"silhouette": silhouette, "davies_bouldin": db,
            "observed_clusters": int(len(unique)),
            "smallest_cluster_percent": float(counts.min() / len(labels) * 100)
            if counts.size else 0.0,
            "largest_cluster_percent": float(counts.max(initial=0) / len(labels) * 100),
            "noise_percent": float((~assigned).mean() * 100),
            "silhouette_scored_rows": len(scoring_idx)}


def search(algorithm: str, values: np.ndarray, silhouette_idx: np.ndarray,
           k_values: list[int], seed: int, min_cluster_percent: float,
           dbscan_settings: dict | None = None):
    """Select the best eligible candidate by silhouette, then Davies-Bouldin."""
    rows = []
    grid = candidates(algorithm, k_values, dbscan_settings)
    for params in grid:
        started = perf_counter()
        estimator, labels = fit_model(algorithm, params, values, seed)
        row = {"algorithm": algorithm, **params, "fit_rows": len(values),
               **internal_scores(values, labels, silhouette_idx),
               "fit_seconds": perf_counter() - started,
               "bic": float(estimator.bic(values)) if algorithm == "gmm" else np.nan}
        row["eligible"] = (np.isfinite(row["silhouette"])
                           and row["smallest_cluster_percent"] >= min_cluster_percent)
        if algorithm == "dbscan":
            row["eligible"] &= (
                min(k_values) <= row["observed_clusters"] <= max(k_values)
                and row["noise_percent"] <= dbscan_settings["max_noise_percent"]
                and row["largest_cluster_percent"] <= dbscan_settings["max_cluster_percent"]
            )
        rows.append(row)
    results = pd.DataFrame(rows)
    eligible = results[results.eligible]
    if eligible.empty:
        raise ValueError(f"No eligible {algorithm} candidate; inspect search space")
    best = eligible.sort_values(["silhouette", "davies_bouldin"],
                                ascending=[False, True]).iloc[0]
    params = {key: type(value)(best[key]) for key, value in grid[0].items()}
    return results, params
