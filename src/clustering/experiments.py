"""Three unsupervised families, explicit search spaces, and fair scoring."""
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

ALGORITHMS = ("kmeans", "agglomerative", "gmm")
BASELINES = {
    "kmeans": {"n_clusters": 4, "n_init": 10},
    "agglomerative": {"n_clusters": 4, "linkage": "ward"},
    "gmm": {"n_clusters": 4, "covariance_type": "diag"},
}


def candidates(algorithm: str, k_values: list[int]):
    """Grid searched on one fixed, unlabeled booking subset."""
    if algorithm == "kmeans":
        return [{"n_clusters": k, "n_init": 10} for k in k_values]
    if algorithm == "agglomerative":
        return [{"n_clusters": k, "linkage": linkage}
                for linkage, k in product(("ward", "complete", "average"), k_values)]
    if algorithm == "gmm":
        return [{"n_clusters": k, "covariance_type": covariance}
                for covariance, k in product(("diag", "spherical"), k_values)]
    raise ValueError(f"Unknown clustering algorithm: {algorithm}")


def fit_model(algorithm: str, params: dict, values: np.ndarray, seed: int):
    """Fit one model and return its hard assignments and fitted estimator."""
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
    """Silhouette on a fixed sub-sample; Davies-Bouldin on all scoring rows."""
    unique, counts = np.unique(labels, return_counts=True)
    sampled = labels[silhouette_idx]
    silhouette = (float(silhouette_score(values[silhouette_idx], sampled))
                  if 1 < len(np.unique(sampled)) < len(sampled) else np.nan)
    db = (float(davies_bouldin_score(values, labels))
          if 1 < len(unique) < len(labels) else np.nan)
    return {"silhouette": silhouette, "davies_bouldin": db,
            "observed_clusters": int(len(unique)),
            "smallest_cluster_percent": float(counts.min() / len(labels) * 100)}


def search(algorithm: str, values: np.ndarray, silhouette_idx: np.ndarray,
           k_values: list[int], seed: int, min_cluster_percent: float):
    """Select the best eligible candidate by silhouette, then Davies-Bouldin."""
    rows = []
    for params in candidates(algorithm, k_values):
        started = perf_counter()
        estimator, labels = fit_model(algorithm, params, values, seed)
        row = {"algorithm": algorithm, **params, "fit_rows": len(values),
               **internal_scores(values, labels, silhouette_idx),
               "fit_seconds": perf_counter() - started,
               "bic": float(estimator.bic(values)) if algorithm == "gmm" else np.nan}
        row["eligible"] = (np.isfinite(row["silhouette"])
                           and row["smallest_cluster_percent"] >= min_cluster_percent)
        rows.append(row)
    results = pd.DataFrame(rows)
    eligible = results[results.eligible]
    if eligible.empty:
        raise ValueError(f"No eligible {algorithm} candidate; inspect search space")
    best = eligible.sort_values(["silhouette", "davies_bouldin"],
                                ascending=[False, True]).iloc[0]
    params = {key: best[key] for key in candidates(algorithm, k_values)[0]}
    params["n_clusters"] = int(params["n_clusters"])
    if "n_init" in params:
        params["n_init"] = int(params["n_init"])
    return results, params
