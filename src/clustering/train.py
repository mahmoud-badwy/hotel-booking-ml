"""Complete, standalone H2 clustering experiment and reproducible outputs."""
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from src.clustering.data import (CATEGORICAL, NUMERIC, INPUT_COLUMNS, audit,
                                 load_h2, make_features)
from src.clustering.experiments import (ALGORITHMS, BASELINES, PREDICTIVE_ALGORITHMS,
                                        fit_model, internal_scores, search)
from src.clustering.inference import NearestClusterAssigner
from src.clustering.plots import (hierarchy_dendrogram, input_distributions,
                                  cluster_projection, pca_plots, search_plot)
from src.clustering.preprocessing import build_preprocessor
from src.clustering.report import write_report
from src.utils.config import load_config, load_yaml, resolve


def _profiles(features: pd.DataFrame, labels: np.ndarray, out: Path):
    profile = features.copy()
    profile["cluster"] = labels
    sizes = profile.groupby("cluster").size().rename("count").to_frame()
    sizes["percent"] = sizes["count"] / len(profile) * 100
    sizes.to_csv(out / "cluster_sizes.csv")
    numeric = profile.groupby("cluster")[NUMERIC].agg(["mean", "median"])
    numeric.to_csv(out / "cluster_numeric_profiles.csv")
    category_rows = []
    summary_rows = []
    grouped = profile.groupby("cluster")
    for cluster in sizes.index:
        row = {"cluster": int(cluster), "count": int(sizes.loc[cluster, "count"]),
               "percent": round(float(sizes.loc[cluster, "percent"]), 1)}
        for column in NUMERIC:
            row[f"median_{column}"] = float(numeric.loc[cluster, (column, "median")])
        group = grouped.get_group(cluster)
        for column in CATEGORICAL:
            frequencies = group[column].fillna("Missing").value_counts(normalize=True)
            row[f"top_{column}"] = f"{frequencies.index[0]} ({frequencies.iloc[0]:.1%})"
            for category, fraction in frequencies.items():
                category_rows.append({"cluster": int(cluster), "feature": column,
                                      "category": category, "proportion": float(fraction)})
        summary_rows.append(row)
    pd.DataFrame(category_rows).to_csv(out / "cluster_categorical_profiles.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "cluster_profiles.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    plotted_sizes = sizes
    if len(sizes) > 30:
        largest = sizes.sort_values("percent", ascending=False).head(20)
        plotted_sizes = pd.concat([sizes.loc[[-1]], largest.drop(index=-1, errors="ignore")]) if -1 in sizes.index else largest
        ax.set_title("20 largest groups and noise (if present)")
    names = ["Noise" if cluster == -1 else str(cluster) for cluster in plotted_sizes.index]
    ax.bar(names, plotted_sizes["percent"], color="#246f91")
    if len(plotted_sizes) > 10:
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.set(xlabel="Cluster", ylabel="Share of profiled bookings (%)")
    fig.tight_layout()
    fig.savefig(out / "cluster_sizes.png", dpi=160)
    plt.close(fig)
    return summary


def _outlier_summary(features: pd.DataFrame):
    rows = []
    for column in NUMERIC:
        values = features[column]
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        rows.append({"feature": column, "missing": int(values.isna().sum()),
                     "skewness": float(values.skew()), "p01": float(values.quantile(0.01)),
                     "median": float(values.median()), "p99": float(values.quantile(0.99)),
                     "max": float(values.max()),
                     "iqr_flag_count": int(((values < q1 - 1.5 * iqr)
                                             | (values > q3 + 1.5 * iqr)).sum())})
    return pd.DataFrame(rows)


def run(model="all", n_jobs=1):
    """Execute all clustering families. `baseline` is an alias for the full workflow."""
    if model not in ("all", "baseline"):
        raise ValueError("Clustering model must be 'all' or 'baseline'")
    if n_jobs < 1:
        raise ValueError("n_jobs must be positive")
    with threadpool_limits(limits=n_jobs):
        return _run()


def _run():
    cfg = load_config()
    settings = {"seed": cfg["project"]["seed"], **load_yaml("configs/clustering.yaml")}
    if not 2 <= min(settings["k_values"]) <= max(settings["k_values"]) < settings["silhouette_rows"] < settings["search_rows"]:
        raise ValueError("Invalid clustering sample sizes or k search space")
    if settings["dendrogram_rows"] > settings["search_rows"]:
        raise ValueError("Dendrogram rows must fit inside search rows")
    out = resolve(cfg["paths"]["outputs_dir"]) / "clustering"
    out.mkdir(parents=True, exist_ok=True)
    frame = load_h2()
    features = make_features(frame)
    data_audit, quality = audit(frame, features)
    data_audit.to_csv(out / "data_audit.csv", index_label="feature")
    frame.select_dtypes(include="number").describe().T.to_csv(out / "numeric_summary.csv")
    _outlier_summary(features).to_csv(out / "input_outlier_summary.csv", index=False)
    (out / "data_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    input_distributions(features, out / "feature_distributions.png")

    preprocessor = build_preprocessor()
    values = preprocessor.fit_transform(features)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite values after clustering preprocessing")
    rng = np.random.default_rng(settings["seed"])
    sample_idx = np.sort(rng.choice(len(values), settings["search_rows"], replace=False))
    score_idx = np.sort(rng.choice(len(sample_idx), settings["silhouette_rows"], replace=False))
    pd.DataFrame({"source_row_0based": sample_idx,
                  "used_for_silhouette": np.isin(np.arange(len(sample_idx)), score_idx)})\
        .to_csv(out / "search_sample_rows.csv", index=False)
    subset = values[sample_idx]

    searches, tuned_params = [], {}
    for algorithm in ALGORITHMS:
        print(f"[clustering search] {algorithm}", flush=True)
        table, params = search(algorithm, subset, score_idx, settings["k_values"],
                               settings["seed"], settings["min_cluster_percent"],
                               dbscan_settings=settings["dbscan"])
        searches.append(table)
        tuned_params[algorithm] = params
    search_table = pd.concat(searches, ignore_index=True)
    search_table.to_csv(out / "search_results.csv", index=False)
    search_plot(search_table, out / "search_silhouette.png")

    final_rows = []
    fitted = {}
    artifact_dir = resolve(cfg["paths"]["artifacts_dir"]) / "clustering"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for algorithm in ALGORITHMS:
        for stage, params in (("baseline", BASELINES[algorithm]),
                              ("tuned", tuned_params[algorithm])):
            fit_values = subset if algorithm == "agglomerative" else values
            if algorithm == "dbscan" and stage == "tuned":
                # Retain the tuned neighborhood count as a share of the fit cohort.
                min_samples = round(params["min_samples"] * len(fit_values) / len(subset))
                params = {**params, "min_samples": max(1, min_samples)}
            print(f"[clustering fit] {algorithm} {stage} {params}", flush=True)
            started = perf_counter()
            estimator, labels = fit_model(algorithm, params, fit_values, settings["seed"])
            elapsed = perf_counter() - started
            eval_labels = labels if algorithm == "agglomerative" else labels[sample_idx]
            scores = internal_scores(subset, eval_labels, score_idx)
            final_rows.append({"algorithm": algorithm, "stage": stage,
                               "parameters": json.dumps(params, sort_keys=True),
                               "fit_rows": len(fit_values), "evaluation_rows": len(subset),
                               "silhouette_rows": len(score_idx), **scores,
                               "fit_clusters": int(len(np.unique(labels[labels >= 0]))),
                               "fit_noise_percent": float((labels < 0).mean() * 100),
                               "fit_seconds": elapsed,
                               "bic": float(estimator.bic(fit_values)) if algorithm == "gmm" else np.nan,
                               "inertia": float(estimator.inertia_) if algorithm == "kmeans" else np.nan})
            fitted[(algorithm, stage)] = (estimator, labels)
            if algorithm in PREDICTIVE_ALGORITHMS:
                pipeline = Pipeline([("features", FunctionTransformer(make_features)),
                                     ("preprocessor", preprocessor),
                                     ("model", estimator)])
                joblib.dump(pipeline, artifact_dir / f"{algorithm}_{stage}.joblib")
    comparison = pd.DataFrame(final_rows)
    comparison.to_csv(out / "comparison.csv", index=False)
    eligible = comparison[(comparison.stage == "tuned")
                          & comparison.algorithm.isin(PREDICTIVE_ALGORITHMS)
                          & (comparison.fit_rows == len(frame))
                          & (comparison.smallest_cluster_percent >= settings["min_cluster_percent"])
                          & comparison.silhouette.notna()]
    if eligible.empty:
        raise ValueError("No full-cohort tuned model met the cluster-size rule")
    selected_row = eligible.sort_values(["silhouette", "davies_bouldin"],
                                        ascending=[False, True]).iloc[0]
    selected = {"algorithm": selected_row.algorithm, "stage": "tuned",
                "parameters": tuned_params[selected_row.algorithm]}
    (out / "selected_model.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    _, selected_labels = fitted[(selected_row.algorithm, "tuned")]
    assignments_idx = np.arange(len(frame))
    pd.DataFrame({"source_row_0based": assignments_idx,
                  "cluster": selected_labels}).to_csv(out / "cluster_assignments.csv", index=False)
    profiles = _profiles(features, selected_labels, out)

    # Keep tuned paths stable and put each baseline under its algorithm folder.
    # Agglomerative fits the search sample; the other families fit the full H2 cohort.
    for algorithm in ALGORITHMS:
        for stage in ("baseline", "tuned"):
            model_out = out / algorithm / stage if stage == "baseline" else out / algorithm
            model_out.mkdir(parents=True, exist_ok=True)
            estimator, labels = fitted[(algorithm, stage)]
            row_indices = sample_idx if algorithm == "agglomerative" else assignments_idx
            pd.DataFrame({"source_row_0based": row_indices, "cluster": labels}).to_csv(
                model_out / "cluster_assignments.csv", index=False)
            _profiles(features.iloc[row_indices], labels, model_out)

            if algorithm == "agglomerative":
                assigner = NearestClusterAssigner(preprocessor, subset, labels)
                joblib.dump(assigner, artifact_dir / f"agglomerative_{stage}_assigner.joblib")
            elif algorithm == "dbscan":
                core_idx = estimator.core_sample_indices_
                if len(core_idx):
                    assigner = NearestClusterAssigner(
                        preprocessor, estimator.components_, estimator.labels_[core_idx],
                        eps=estimator.eps)
                    joblib.dump(assigner, artifact_dir / f"dbscan_{stage}_assigner.joblib")

    dbscan_profiles = pd.read_csv(out / "dbscan" / "cluster_profiles.csv")

    pca = PCA(svd_solver="full").fit(values)
    pca_coordinates = pca.transform(subset)[:, :2]
    pca_plots(pca, pca_coordinates, selected_labels[sample_idx], out)
    for algorithm in ALGORITHMS:
        for stage in ("baseline", "tuned"):
            labels = fitted[(algorithm, stage)][1]
            plotted_labels = labels if algorithm == "agglomerative" else labels[sample_idx]
            model_out = out / algorithm / stage if stage == "baseline" else out / algorithm
            cluster_projection(pca, pca_coordinates, plotted_labels,
                               model_out / "clusters_pca.png",
                               f"{algorithm} {stage}, PCA display only")
    dendro_linkage = tuned_params["agglomerative"]["linkage"]
    hierarchy_dendrogram(subset[:settings["dendrogram_rows"]], dendro_linkage,
                          out / "hierarchical_dendrogram.png")
    joblib.dump(preprocessor, artifact_dir / "preprocessor.joblib")
    joblib.dump(pca, artifact_dir / "visualization_pca.joblib")
    joblib.dump(fitted[("agglomerative", "tuned")][0], artifact_dir / "agglomerative_tuned.joblib")
    manifest = {"sha256": hashlib.sha256(resolve(cfg["paths"]["raw_data"]).read_bytes()).hexdigest(),
                "python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                "settings": settings, "transformed_features": int(values.shape[1]),
                "feature_names": preprocessor.get_feature_names_out().tolist(),
                "input_columns": INPUT_COLUMNS, "selected": selected}
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(out, quality, comparison, selected, profiles, dbscan_profiles,
                 pca, settings, manifest)
    print(f"[clustering] selected {selected} -> {out}")
    return comparison
