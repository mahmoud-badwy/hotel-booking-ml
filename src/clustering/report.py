"""Generate a report tied to actual run outputs."""

def write_report(out, metrics, quality, sizes, numeric, cats, variance):
    sections = []
    for c in sizes.index:
        modes = []
        for feature in ['Meal', 'MarketSegment', 'CustomerType', 'ReservedRoomType']:
            row = cats[(cats.cluster == c) & (cats.feature == feature)].sort_values('proportion', ascending=False).iloc[0]
            modes.append(f"{feature}: {row['category']} ({row['proportion']:.1%})")
        sections.append(f"### Cluster {c}\n\n{int(sizes.loc[c,'count']):,} bookings ({sizes.loc[c,'percent']:.1f}%). "
                        f"Median lead time: {numeric.loc[c,('LeadTime','median')]:g} days; "
                        f"median stay: {numeric.loc[c,('TotalNights','median')]:g} nights; "
                        f"median adults/children/babies: {numeric.loc[c,('Adults','median')]:g}/"
                        f"{numeric.loc[c,('Children','median')]:g}/{numeric.loc[c,('Babies','median')]:g}. "
                        + '; '.join(modes) + '.\n')
    report = f'''# Milestone 1: Clustering progress report

## Scope and objective

Discover descriptive segments of City Hotel booking records based on lead time, stay duration, party composition, meal, booking channel segment, customer type and reserved room. Rows are bookings, not verified unique customers. This report covers the clustering contribution only; regression/classification baselines and the complete team progress report remain team responsibilities.

The analysis is retrospective segmentation of the published booking snapshots, using a conservative subset of non-outcome attributes. The dataset paper describes extraction relative to the day before arrival, using change logs where available. This is **not a verified booking-creation-time dataset**. Booking attributes may have been amended; the original initial values cannot be recovered from this CSV. No prospective performance or causal claim is made.

## Data verification and EDA

The input has {quality['rows']:,} rows and {quality['source_columns']} source columns, matching H2. Original source names are retained. String whitespace is stripped and literal NULL/empty strings become missing values, including padded agency/company IDs. See `data_audit.csv` for types, missingness and cardinalities, `numeric_summary.csv` for ranges and distributions, and `feature_distributions.png` for the clustering inputs.

There are {quality['duplicate_rows_after_string_cleanup']:,} duplicate rows after string cleanup. They are retained because identical anonymized attributes do not establish duplicate booking identities. There are {quality['zero_nights_rows']:,} zero-night records and {quality['zero_known_guests_rows']:,} records whose known adult/child/baby counts sum to zero. These are retained and flagged rather than silently discarded. Their business meaning is uncertain, and sensitivity analysis is planned. The {quality['missing_children_rows']} missing Children values are median-imputed. No rows are filtered using cancellation, status, price, or final outcome. Extreme nonnegative values remain; log transforms temper their distance influence. Negative model-input counts/durations cause an explicit error.

## Feature decisions and preliminary leakage audit

| Source columns | Decision and reason |
|---|---|
| LeadTime | Include: booking lead-time pattern; log-transformed and scaled. Arrival amendments can affect the recorded value. |
| StaysInWeekendNights, StaysInWeekNights | Sum into TotalNights; exclude component columns to avoid counting duration twice. Published values may reflect amended plans. |
| Adults, Children, Babies | Include party composition; counts may have been amended. |
| Meal | Include requested package; map Undefined to SC (both no meal package per paper). |
| MarketSegment | Include booking segment; encode nominal categories. |
| CustomerType | Include booking relationship/type; nominal encoding. |
| ReservedRoomType | Include reserved product; nominal encoding; room codes are not ordered quality levels. |
| IsCanceled, ReservationStatus, ReservationStatusDate | Exclude: final outcome/status and status timing. Never passed to preprocessing, clustering, scoring, parameter selection, or cluster naming. |
| ADR | Exclude: financial transaction-derived measure; avoid outcome/price-driven segments and questionable early availability. |
| AssignedRoomType, BookingChanges, DaysInWaitingList | Exclude operational allocation and lifecycle progression information. |
| DepositType | Exclude: the paper derives it from payments before arrival/cancellation; it is not safely treated as the initial booking's deposit policy. |
| RequiredCarParkingSpaces, TotalOfSpecialRequests | Exclude conservative baseline: requests may accumulate/change and original timing is not available. |
| Country, Agent, Company | Exclude high-cardinality geography/identifier fields to keep distances and interpretation manageable. Numeric-looking IDs are never treated as magnitudes. |
| DistributionChannel | Exclude to avoid giving correlated channel information extra weight alongside MarketSegment. |
| ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth | Exclude from this behavior-focused baseline to avoid calendar-driven segmentation; seasonal analysis can be added separately. |
| IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | Exclude from this compact baseline, avoiding sparse historical behavior dominating distance. Prior history is not inherently a current-outcome leak, but its availability would need review before inclusion. |

This accounts for all 31 source columns. The explicit input allowlist is in `src/clustering/data.py`. Correlation with an outcome is not itself proof of leakage; the concern is semantic meaning and availability. Selected snapshots still have timing limitations, disclosed above.

## Reusable preprocessing and experimental protocol

Five numeric features (LeadTime, TotalNights, Adults, Children, Babies) use median imputation, log(1+x), then standard scaling. Log transforms limit the effect of long tails without removing observations. Four categorical features use a Missing category and full one-hot encoding, with unseen categories ignored on subsequent transformation. One-hot indicators are not individually standardized: rare categories should not be amplified merely because they are rare. A categorical mismatch contributes two units of squared distance within its field. Numeric/categorical weighting is an explicit baseline assumption; rare count features can still influence clustering after scaling.

All preprocessing and clustering fit the entire H2 cohort because this is descriptive, transductive clustering. There is no supervised target, supervised CV, or held-out generalization claim. This module does not read or change a supervised split. Its full-cohort fitted preprocessing and cluster assignments must **not** be reused as learned supervised features: any such integration would require fitting within the supervised training partition/fold. The team's supervised test labels and evaluation remain outside this module.

## Initial untuned experiment

K-Means uses k={metrics['n_clusters']}, k-means++ initialization, n_init={metrics['n_init']}, max_iter={metrics['max_iter']} and seed={metrics['seed']}. The configured cluster count is a provisional, predeclared small segmentation granularity for an interpretable baseline, **not a validated natural cluster count**. Only one k is investigated; this is intentionally not a tuned experiment. Multiple initializations are part of this fixed estimator configuration, not a search across k.

| Measure | Result | Scope |
|---|---:|---|
| Rows fitted | {metrics['rows_fit']:,} | Full H2 |
| Transformed dimensions | {metrics['transformed_features']} | All features used by K-Means |
| Silhouette | {metrics['silhouette']:.4f} | Fixed random sample of {metrics['silhouette_rows']:,} rows; Euclidean distance |
| Daviesâ€“Bouldin | {metrics['davies_bouldin']:.4f} | Full transformed cohort |
| Inertia | {metrics['inertia']:.2f} | Full cohort; representation-dependent |
| Preprocessing seconds | {metrics['preprocessing_seconds']:.3f} | Measured runtime |
| K-Means fit seconds | {metrics['model_fit_seconds']:.3f} | Single-thread numerical libraries |

Higher silhouette and lower Daviesâ€“Bouldin are preferable under a consistent representation. Neither establishes true classes or business validity. Silhouette is computed within the documented sample, not as every sampled point's distance to all 79,330 rows. Sample row IDs are saved. These are preliminary descriptive results, not an optimized benchmark.

## Visualization and interpretation

PCA is fitted to the same transformed features solely for a two-dimensional display. K-Means is fitted in the complete transformed space. PC1 and PC2 explain {variance[0]:.1%} and {variance[1]:.1%}, respectively ({sum(variance):.1%} total). The plot shows a fixed random sample of at most 10,000 bookings; projection overlap does not prove the full-space clusters overlap equally. This visualization does not replace the final supervised PCA/LDA experiments.

![PCA visualization](clusters_pca.png)

![Cluster sizes](cluster_sizes.png)

{chr(10).join(sections)}

Inspect whether party composition separates the groups and whether lead time and stay length distinguish bookings within those groups. Small clusters associated with rare child/baby counts deserve scrutiny: standardizing a rare count feature can encourage a small distinct group. Feature-weighting sensitivity is therefore a priority before claiming robust business segments.

Profiles describe typical attributes and category prevalence, not mutually exclusive business definitions. Cluster numbers are arbitrary. Compare medians alongside means and full categorical proportions in the accompanying CSVs before attaching business names. No cancellation-based names are used.

## Limitations and Milestone 2 plan

1. Investigate k=2 through 10 for K-Means using silhouette, Daviesâ€“Bouldin, cluster sizes, and interpretability; report baseline and selected results. Use fixed scoring samples and record every trial. Do not choose parameters using IsCanceled or ADR.
2. Add Agglomerative Clustering on a documented fixed representative/random subset (for example 5,000 rows), evaluate suitable linkage/cluster-count settings and show a smaller-subset dendrogram. Keep ward linkage paired with Euclidean distance.
3. Add GMM with a documented component-count/covariance search; report internal scores and model-specific BIC/AIC as supplementary evidence. Compare all three algorithms before and after optimization, disclosing any differences in fit/scoring cohorts.
4. Assess sensitivity to initialization, feature weighting, duplicate retention, unusual zero-night/zero-guest records, and sampling. Strong rare-party clusters may partly reflect scaling, not a uniquely correct segmentation.
5. Extend the project interface to show clustering results. Optional fitted pipelines can be regenerated locally; exclude serialized models from the submitted ZIP.
6. Merge this work with the team's regression/classification experiments, supervised split protocol, PCA/LDA comparisons, and final leakage audit.

## Contributions and submission integration

This package is an implementation aid. Team member names, IDs, accounts and actual contributions must be supplied by the team; none are fabricated. Add the team GitHub URL and the submitted commit SHA to the main README. Commit the reviewed source and results through members' own accounts. The whole Milestone 1 submission also requires the team's other two task baselines and consolidated progress report.

## References

- Course specification: CSE382_Project_Description_Milestones.pdf, Sections 6, 10â€“12, 16 and 18.
- AntÃ³nio, Almeida and Nunes, Hotel booking demand datasets, Data in Brief 22 (2019), 41â€“49: https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/ (variable definitions and snapshot limitations).
- H2 mirror: https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv

Additional baseline checks are in `REVIEW_DIAGNOSTICS.md`, including per-cluster silhouette and initialization stability. These checks do not select a new baseline.

The exact input SHA-256, software versions, feature names, and configuration are in `run_manifest.json`.
'''
    (out / 'CLUSTERING_REPORT.md').write_text(report)

