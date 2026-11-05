# Review diagnostics

The fixed baseline is retained. Additional seeds test initialization stability; no seed or parameter is selected by these results.

| Seed | Adjusted Rand agreement with baseline |
|---|---:|
| 7 | 0.9998 |
| 21 | 1.0000 |
| 84 | 0.9998 |

ARI compares two unsupervised assignments, not cancellation labels. High seed agreement does not prove robustness to different features or data samples.

Per-cluster silhouette scores and negative-score fractions are in silhouette_by_cluster.csv. Scores use the same configured sample as the baseline; small clusters have less precise estimates.

input_outlier_summary.csv records skewness, quantiles and IQR flags. For sparse counts, IQR may be zero and flag any nonzero value; flags are diagnostic and never automatic removal rules.

The artifact now includes deterministic feature engineering, so it accepts raw source-column records. Numeric profiles retain observed values (missing values omitted from summaries), while fitting uses imputed values.

Milestone 1 baseline requirements are covered. Cluster-count search, systematic optimization and additional algorithms remain Milestone 2 work. Team identity, GitHub history and the other tasks must be supplied by the team.
