"""Generate the clustering report from measured outputs only."""
from math import isfinite


def _table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(key, "")) for key in columns) + " |")
    return "\n".join(lines)


def write_report(out, quality, comparison, selected, profiles, dbscan_profiles,
                 pca, settings, manifest):
    """Write a source-linked report with actual experiment counts and scores."""
    metrics = []
    for row in comparison.to_dict("records"):
        metrics.append({
            "algorithm": row["algorithm"], "stage": row["stage"],
            "parameters": row["parameters"], "fit_rows": row["fit_rows"],
            "silhouette": f"{row['silhouette']:.4f}" if isfinite(row["silhouette"]) else "—",
            "davies_bouldin": f"{row['davies_bouldin']:.4f}" if isfinite(row["davies_bouldin"]) else "—",
            "fit_clusters": row["fit_clusters"],
            "fit_noise_percent": f"{row['fit_noise_percent']:.2f}%",
            "noise_percent": f"{row['noise_percent']:.2f}%",
            "silhouette_scored_rows": row["silhouette_scored_rows"],
            "smallest_cluster_percent": f"{row['smallest_cluster_percent']:.2f}%",
            "fit_seconds": f"{row['fit_seconds']:.2f}",
        })
    profile_rows = []
    for row in profiles.to_dict("records"):
        profile_rows.append({key: f"{value:.1f}" if isinstance(value, float) else value
                             for key, value in row.items()})
    cumulative = pca.explained_variance_ratio_.cumsum()
    components_90 = int((cumulative >= 0.9).argmax() + 1)
    selected_row = comparison[(comparison.algorithm == selected["algorithm"])
                              & (comparison.stage == "tuned")].iloc[0]
    hierarchy_row = comparison[(comparison.algorithm == "agglomerative")
                               & (comparison.stage == "tuned")].iloc[0]
    dbscan_row = comparison[(comparison.algorithm == "dbscan")
                             & (comparison.stage == "tuned")].iloc[0]
    density_profiles = dbscan_profiles[[
        "cluster", "count", "percent", "median_LeadTime", "median_TotalNights",
        "median_Adults", "median_Children", "median_Babies",
    ]].rename(columns={"cluster": "group"})
    density_profiles["group"] = density_profiles["group"].map(
        lambda label: "Noise" if label == -1 else f"Cluster {label}"
    )
    by_lead = profiles.sort_values("median_LeadTime")
    low_lead, high_lead = by_lead.iloc[0], by_lead.iloc[-1]
    report = f"""# H2 booking clustering: complete experiment report

## Scope and source

This is a reproducible, **unsupervised** segmentation of the 79,330 City Hotel booking snapshots. It covers the clustering requirements in Sections 6, 9-12, 16-17 and 19 of the supplied CSE382 project specification. The application and the separate supervised PCA/LDA comparisons belong to the team integration work.

The original [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) documents the H2 schema and warns that published fields combine booking records with derived or changed information. The input SHA-256 is `{manifest['sha256']}`. The run uses seed {settings['seed']}; software versions and the exact search space are in `run_manifest.json`.

## Data understanding and treatment

The input has {quality['source_rows']:,} rows and {quality['source_columns']} source columns. Text whitespace and the literal `NULL`/empty markers are normalized to missing values. The {quality['duplicate_rows_retained']:,} exact duplicate rows are retained: identical anonymized records do not prove that two bookings are the same transaction. No row is removed. {quality['missing_children']:,} `Children` values are missing and median-imputed inside the clustering preprocessor. There are {quality['zero_night_bookings']:,} zero-night bookings and {quality['zero_known_guests']:,} rows with zero known guests; these are retained and disclosed.

`data_audit.csv` records data types, missingness and cardinality for every source field; `numeric_summary.csv`, `input_outlier_summary.csv`, and the following figure document ranges, skew and unusual values. IQR outlier flags are diagnostics, not automatic deletion rules.

![Input distributions](feature_distributions.png)

## Feature selection and leakage audit

The input allowlist contains `LeadTime`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `Meal`, `MarketSegment`, `CustomerType`, and `ReservedRoomType`. The two stay fields are summed into `TotalNights` and then removed to avoid counting duration twice. `Undefined` meal is grouped with `SC` (no meal package). These fields describe travel planning, product choice and party composition. The analysis is retrospective: the published snapshot may not equal the exact state when the booking first entered the PMS, so clusters are **not** claimed to be valid prospective customer predictions.

`IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, and `ADR` never enter feature construction, preprocessing, scoring, tuning, PCA, or cluster naming. `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, and `DepositType` are excluded because allocation, lifecycle changes or derived payment states may reflect events after initial booking. `RequiredCarParkingSpaces` and `TotalOfSpecialRequests` are excluded because their original timing cannot be verified. `Country`, `Agent`, and `Company` are excluded to avoid high-cardinality or identifier-driven distances. `DistributionChannel` overlaps with `MarketSegment`; calendar fields and sparse prior-history fields are excluded from this compact behavioural representation. The allowlist makes any unlisted source field unavailable to the model.

Numeric inputs receive median imputation, `log1p`, standard scaling and clipping at ±3 standard deviations. This keeps long-tailed counts finite and prevents very rare extreme values from dominating Euclidean distances. Categorical inputs receive an explicit missing category and one-hot encoding; unseen categories are ignored at inference. All transformations are fitted as part of the clustering run and saved with the selected model. The full-cohort fitted preprocessor must not be reused inside supervised cross-validation.

## Experimental protocol

The experiment compares K-Means, agglomerative clustering, Gaussian mixtures, and DBSCAN. The first three baselines use four clusters. DBSCAN starts with `eps=0.5` and `min_samples=5`. All four searches use the same {settings['search_rows']:,} bookings. K-Means, agglomerative clustering, and GMM search k={min(settings['k_values'])}…{max(settings['k_values'])}; DBSCAN searches neighborhood radius and minimum neighborhood count and derives its own number of clusters. The full grids are recorded in `search_results.csv` and `run_manifest.json`.

Every cluster in a search candidate must contain at least {settings['min_cluster_percent']}% of the search rows. DBSCAN candidates must also produce {min(settings['k_values'])}–{max(settings['k_values'])} clusters, leave at most {settings['dbscan']['max_noise_percent']:g}% as noise, and keep the largest cluster at or below {settings['dbscan']['max_cluster_percent']:g}% of all search rows. These limits keep fragmented and nearly single-cluster solutions out of model selection. The highest eligible silhouette wins, with lower Davies–Bouldin breaking ties.

Silhouette uses a fixed set of up to {settings['silhouette_rows']:,} search rows, and Davies–Bouldin uses the {settings['search_rows']:,}-row search cohort. Both omit DBSCAN's noise label (`-1`). The actual number of rows included in silhouette and the noise share in the scoring cohort are shown below. DBSCAN scores describe its assigned subset. GMM BIC and K-Means inertia are reported separately in the CSV.

![Parameter search](search_silhouette.png)

After search, baseline and tuned K-Means, GMM, and DBSCAN are fitted on the entire H2 cohort. The final DBSCAN baseline keeps its defaults, while the tuned run scales `min_samples` by the ratio of full-cohort to search-cohort size and rounds to the nearest integer. Identical transformed vectors are represented once by DBSCAN with their original row counts as weights, and labels are expanded back to all bookings. Agglomerative models use the fixed {settings['search_rows']:,}-row subset for fitting. Its dendrogram uses a smaller subset. All final scores use the documented scoring cohort, and full-fit cluster counts and noise shares summarize the rows actually fitted.

{_table(metrics, ['algorithm', 'stage', 'parameters', 'fit_rows', 'fit_clusters', 'fit_noise_percent', 'silhouette', 'silhouette_scored_rows', 'davies_bouldin', 'noise_percent', 'smallest_cluster_percent', 'fit_seconds'])}

Each family has tuned assignments, numeric and categorical profiles, a size chart, and a PCA view under `outputs/clustering/<algorithm>/`; its baseline files are under `outputs/clustering/<algorithm>/baseline/`. Agglomerative's files describe its {settings['search_rows']:,}-row fitted sample; the other three describe all 79,330 bookings. The application exposes both stages for all four algorithms. For a new booking, K-Means and GMM use native `predict`. The agglomerative GUI assignment takes the nearest fitted sample booking's label; DBSCAN takes the nearest fitted core booking's label only within `eps`, and otherwise returns noise. These fixed-model extensions are documented in `docs/clustering/inference.md`; they do not refit the algorithms. The untuned DBSCAN baseline produces many small groups, so its results are chiefly useful for comparison.

## DBSCAN segments and noise

On the full cohort, the tuned DBSCAN configuration `{dbscan_row['parameters']}` produced {dbscan_row['fit_clusters']} clusters and labeled {dbscan_row['fit_noise_percent']:.2f}% of bookings as noise. Noise indicates sparse local neighborhoods under these settings. Membership and original-unit profiles are in `dbscan/cluster_assignments.csv` and `dbscan/cluster_profiles.csv`.

{_table(density_profiles.to_dict("records"), list(density_profiles.columns))}

![DBSCAN cluster and noise sizes](dbscan/cluster_sizes.png)

## Selected segmentation and interpretation

The selected full-cohort model is **{selected['algorithm']}** with `{selected_row['parameters']}`. Its silhouette is {selected_row['silhouette']:.4f} and Davies–Bouldin is {selected_row['davies_bouldin']:.4f} on the documented scoring cohort. Selection requires an eligible cluster balance, full-cohort fitting, and a model that can assign an unseen booking using its native prediction method. K-Means and GMM meet the deployment criteria. The tuned hierarchy scores {hierarchy_row['silhouette']:.4f} and uses {hierarchy_row['fit_rows']:,} fit rows. DBSCAN describes dense segments and noise across the full cohort. Cluster IDs are arbitrary. Internal indices describe the geometry of the chosen representation.

The following profiles use original units and category modes across the full H2 cohort. Read the numeric median alongside the mean in `cluster_numeric_profiles.csv` and all category proportions in `cluster_categorical_profiles.csv` before naming segments.

{_table(profile_rows, list(profiles.columns))}

The clearest observed contrast is lead time: cluster {int(low_lead['cluster'])} has a median of {low_lead['median_LeadTime']:.0f} days and contains {low_lead['percent']:.1f}% of bookings, while cluster {int(high_lead['cluster'])} has a median of {high_lead['median_LeadTime']:.0f} days and contains {high_lead['percent']:.1f}%. Their median party sizes are {low_lead['median_Adults']:.0f} and {high_lead['median_Adults']:.0f} adults, respectively. These are descriptions of the selected partition, not causal explanations or verified customer identities.

![Cluster sizes](cluster_sizes.png)

## PCA visualization and LDA boundary

PCA is fitted to the full transformed matrix **after** clustering feature preprocessing. The first two components explain {pca.explained_variance_ratio_[0]:.1%} and {pca.explained_variance_ratio_[1]:.1%} of variance ({cumulative[1]:.1%} together); {components_90} components reach at least 90%. PCA is used for display, while every clustering model and internal metric uses the full transformed feature space. Visual overlap in two dimensions cannot prove overlap in that full space. See [PCA documentation](https://scikit-learn.org/stable/modules/decomposition.html).

![PCA cumulative variance](pca_explained_variance.png)

![PCA cluster view](clusters_pca.png)

![Hierarchical dendrogram](hierarchical_dendrogram.png)

LDA is **not** fitted in this clustering workflow. Linear Discriminant Analysis needs class labels and is a [supervised dimensionality-reduction method](https://scikit-learn.org/stable/modules/lda_qda.html). Using `IsCanceled` would leak an outcome into supposedly unsupervised clusters; using cluster IDs as LDA labels would only redraw the discovered partition. The course specification places original/PCA/LDA comparisons with the classification task, so those experiments should be run there.

## Algorithm choice and limitations

K-Means scales to the full cohort and gives clear centroids, but favors compact roughly convex groups. Agglomerative clustering exposes a hierarchy and supports a dendrogram, but its pairwise work makes full-H2 fitting impractical. GMM offers soft membership and different covariance assumptions. DBSCAN finds density-connected groups and identifies sparse bookings as noise. Its results depend on neighborhood settings, feature scaling, and the density of the fitting cohort. See [scikit-learn's DBSCAN documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html) for the weighted fitting procedure.

The most important sensitivity limits are one-hot distance weighting, rare party counts, fixed duplicate retention, the hierarchy sample, and reliance on internal validation. The saved prediction pipeline applies the same feature engineering and preprocessing when a new booking arrives.

## Reproduction and files

From the project root, place original H2 at `data/raw/H2.csv`, install `requirements.txt`, and run `python main.py train --task clustering --model all`. The run overwrites `outputs/clustering/`, writes audit/search/comparison/profile tables and figures there, and saves fitted objects under ignored `artifacts/clustering/`. It never reads or writes the regression or classification split.

Source and method references: [António et al. (2019)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/), [scikit-learn clustering guide](https://scikit-learn.org/stable/modules/clustering.html), [Gaussian mixture guide](https://scikit-learn.org/stable/modules/mixture.html), [PCA guide](https://scikit-learn.org/stable/modules/decomposition.html), and [LDA guide](https://scikit-learn.org/stable/modules/lda_qda.html). The supplied CSE382 project PDF supplies the assessment requirements; these references support the method explanations, not the measured results above.
"""
    (out / "CLUSTERING_REPORT.md").write_text(report, encoding="utf-8")
