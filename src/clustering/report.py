"""Generate the clustering report from measured outputs only."""
import json


def _table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(key, "")) for key in columns) + " |")
    return "\n".join(lines)


def write_report(out, quality, search_table, comparison, selected, profiles,
                 pca, settings, manifest):
    """Write a source-linked report with actual experiment counts and scores."""
    metrics = []
    for row in comparison.to_dict("records"):
        metrics.append({
            "algorithm": row["algorithm"], "stage": row["stage"],
            "parameters": row["parameters"], "fit_rows": row["fit_rows"],
            "silhouette": f"{row['silhouette']:.4f}",
            "davies_bouldin": f"{row['davies_bouldin']:.4f}",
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

Three model families were **actually run**: K-Means, agglomerative clustering, and Gaussian mixtures. Their fixed baseline settings use four clusters. Parameter search uses the same {settings['search_rows']:,} reproducibly sampled rows for each family and searches k={min(settings['k_values'])}…{max(settings['k_values'])}. K-Means searches k with `n_init=10`; agglomerative searches `ward`, `complete`, and `average` linkage; GMM searches diagonal and spherical covariance. Each candidate is scored by silhouette on the same {settings['silhouette_rows']:,} rows and Davies–Bouldin on all search rows. A candidate must give every observed cluster at least {settings['min_cluster_percent']}% of the search cohort. Highest silhouette wins; lower Davies–Bouldin breaks a tie. GMM BIC is reported as a model-specific diagnostic, not compared with K-Means inertia or treated as a common score. Every candidate and fit time is in `search_results.csv`.

![Parameter search](search_silhouette.png)

After selection, baseline and tuned K-Means and GMM are refitted on the entire H2 cohort. Agglomerative models fit the fixed {settings['search_rows']:,}-row subset because a full 79,330-row hierarchy is costly; the dendrogram uses a smaller labeled subset for legibility. All final internal scores below use the same search cohort and fixed silhouette sample. Fit-cohort sizes differ and are disclosed. Scores are descriptive internal indices, not ground-truth accuracy; [scikit-learn's clustering guide](https://scikit-learn.org/stable/modules/clustering.html) discusses their geometry and limitations.

{_table(metrics, ['algorithm', 'stage', 'parameters', 'fit_rows', 'silhouette', 'davies_bouldin', 'smallest_cluster_percent', 'fit_seconds'])}

## Selected segmentation and interpretation

The selected full-cohort model is **{selected['algorithm']}** with `{selected_row['parameters']}`. Its silhouette is {selected_row['silhouette']:.4f} and Davies–Bouldin is {selected_row['davies_bouldin']:.4f} on the documented scoring cohort. Selection requires an eligible cluster balance **and coverage of all 79,330 H2 rows** so the final assignments and saved model apply to the complete dataset. The tuned hierarchy scores {hierarchy_row['silhouette']:.4f} on the same scoring cohort, but it was fitted to only {hierarchy_row['fit_rows']:,} rows and has no native way to assign unseen rows; it is retained as the required comparison and structural analysis rather than selected for full-cohort use. Cluster IDs are arbitrary. These indices favor compact, separated shapes and do not establish that the groups are stable business segments.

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

K-Means scales to the full cohort and gives clear centroids, but favors compact roughly convex groups. Agglomerative clustering exposes a hierarchy and supports a dendrogram, but its pairwise work makes full-H2 fitting impractical. GMM permits soft membership and different covariance assumptions, but its Gaussian components need not correspond to meaningful customer types and can be sensitive to representation. DBSCAN was considered as a candidate in the specification but **was not run** in this experiment; the three actually tested families satisfy the required minimum. No claims are made about unrun methods. PCA and LDA are not interchangeable, and no cancellation labels or ADR were used to select a clustering model.

The most important sensitivity limits are one-hot distance weighting, rare party counts, fixed duplicate retention, the hierarchy sample, and the use of internal rather than external validation. A future study could test other feature weightings and sample seeds. The saved selected full-cohort pipeline can assign new bookings after the same feature engineering; agglomerative clustering has no native prediction for new bookings.

## Reproduction and files

From the project root, place original H2 at `data/raw/H2.csv`, install `requirements.txt`, and run `python main.py train --task clustering --model all`. The run overwrites `outputs/clustering/`, writes audit/search/comparison/profile tables and figures there, and saves fitted objects under ignored `artifacts/clustering/`. It never reads or writes the regression or classification split.

Source and method references: [António et al. (2019)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/), [scikit-learn clustering guide](https://scikit-learn.org/stable/modules/clustering.html), [Gaussian mixture guide](https://scikit-learn.org/stable/modules/mixture.html), [PCA guide](https://scikit-learn.org/stable/modules/decomposition.html), and [LDA guide](https://scikit-learn.org/stable/modules/lda_qda.html). The supplied CSE382 project PDF supplies the assessment requirements; these references support the method explanations, not the measured results above.
"""
    (out / "CLUSTERING_REPORT.md").write_text(report, encoding="utf-8")
