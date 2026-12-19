# H2 booking clustering: complete experiment report

## Scope and source

This is a reproducible, **unsupervised** segmentation of the 79,330 City Hotel booking snapshots. It covers the clustering requirements in Sections 6, 9-12, 16-17 and 19 of the supplied CSE382 project specification. The application and the separate supervised PCA/LDA comparisons belong to the team integration work.

The original [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) documents the H2 schema and warns that published fields combine booking records with derived or changed information. The input SHA-256 is `6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`. The run uses seed 42; software versions and the exact search space are in `run_manifest.json`.

## Data understanding and treatment

The input has 79,330 rows and 31 source columns. Text whitespace and the literal `NULL`/empty markers are normalized to missing values. The 25,902 exact duplicate rows are retained: identical anonymized records do not prove that two bookings are the same transaction. No row is removed. 4 `Children` values are missing and median-imputed inside the clustering preprocessor. There are 331 zero-night bookings and 167 rows with zero known guests; these are retained and disclosed.

`data_audit.csv` records data types, missingness and cardinality for every source field; `numeric_summary.csv`, `input_outlier_summary.csv`, and the following figure document ranges, skew and unusual values. IQR outlier flags are diagnostics, not automatic deletion rules.

![Input distributions](feature_distributions.png)

## Feature selection and leakage audit

The input allowlist contains `LeadTime`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `Meal`, `MarketSegment`, `CustomerType`, and `ReservedRoomType`. The two stay fields are summed into `TotalNights` and then removed to avoid counting duration twice. `Undefined` meal is grouped with `SC` (no meal package). These fields describe travel planning, product choice and party composition. The analysis is retrospective: the published snapshot may not equal the exact state when the booking first entered the PMS, so clusters are **not** claimed to be valid prospective customer predictions.

`IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, and `ADR` never enter feature construction, preprocessing, scoring, tuning, PCA, or cluster naming. `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, and `DepositType` are excluded because allocation, lifecycle changes or derived payment states may reflect events after initial booking. `RequiredCarParkingSpaces` and `TotalOfSpecialRequests` are excluded because their original timing cannot be verified. `Country`, `Agent`, and `Company` are excluded to avoid high-cardinality or identifier-driven distances. `DistributionChannel` overlaps with `MarketSegment`; calendar fields and sparse prior-history fields are excluded from this compact behavioural representation. The allowlist makes any unlisted source field unavailable to the model.

Numeric inputs receive median imputation, `log1p`, standard scaling and clipping at ±3 standard deviations. This keeps long-tailed counts finite and prevents very rare extreme values from dominating Euclidean distances. Categorical inputs receive an explicit missing category and one-hot encoding; unseen categories are ignored at inference. All transformations are fitted as part of the clustering run and saved with the selected model. The full-cohort fitted preprocessor must not be reused inside supervised cross-validation.

## Experimental protocol

The experiment compares K-Means, agglomerative clustering, Gaussian mixtures, and DBSCAN. The first three baselines use four clusters. DBSCAN starts with `eps=0.5` and `min_samples=5`. All four searches use the same 2,000 bookings. K-Means, agglomerative clustering, and GMM search k=2…7; DBSCAN searches neighborhood radius and minimum neighborhood count and derives its own number of clusters. The full grids are recorded in `search_results.csv` and `run_manifest.json`.

Every cluster in a search candidate must contain at least 1.0% of the search rows. DBSCAN candidates must also produce 2–7 clusters, leave at most 10% as noise, and keep the largest cluster at or below 85% of all search rows. These limits keep fragmented and nearly single-cluster solutions out of model selection. The highest eligible silhouette wins, with lower Davies–Bouldin breaking ties.

Silhouette uses a fixed set of up to 900 search rows, and Davies–Bouldin uses the 2,000-row search cohort. Both omit DBSCAN's noise label (`-1`). The actual number of rows included in silhouette and the noise share in the scoring cohort are shown below. DBSCAN scores describe its assigned subset. GMM BIC and K-Means inertia are reported separately in the CSV.

![Parameter search](search_silhouette.png)

After search, baseline and tuned K-Means, GMM, and DBSCAN are fitted on the entire H2 cohort. The final DBSCAN baseline keeps its defaults, while the tuned run scales `min_samples` by the ratio of full-cohort to search-cohort size and rounds to the nearest integer. Identical transformed vectors are represented once by DBSCAN with their original row counts as weights, and labels are expanded back to all bookings. Agglomerative models use the fixed 2,000-row subset for fitting. Its dendrogram uses a smaller subset. All final scores use the documented scoring cohort, and full-fit cluster counts and noise shares summarize the rows actually fitted.

| algorithm | stage | parameters | fit_rows | fit_clusters | fit_noise_percent | silhouette | silhouette_scored_rows | davies_bouldin | noise_percent | smallest_cluster_percent | fit_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kmeans | baseline | {"n_clusters": 4, "n_init": 10} | 79330 | 4 | 0.00% | 0.1915 | 900 | 1.6291 | 0.00% | 6.20% | 2.16 |
| kmeans | tuned | {"n_clusters": 2, "n_init": 10} | 79330 | 2 | 0.00% | 0.2240 | 900 | 1.9265 | 0.00% | 29.15% | 2.61 |
| agglomerative | baseline | {"linkage": "ward", "n_clusters": 4} | 2000 | 4 | 0.00% | 0.1918 | 900 | 1.5840 | 0.00% | 5.95% | 0.32 |
| agglomerative | tuned | {"linkage": "ward", "n_clusters": 3} | 2000 | 3 | 0.00% | 0.2709 | 900 | 1.4737 | 0.00% | 5.95% | 0.13 |
| gmm | baseline | {"covariance_type": "diag", "n_clusters": 4} | 79330 | 4 | 0.00% | 0.0663 | 900 | 3.1725 | 0.00% | 2.40% | 3.14 |
| gmm | tuned | {"covariance_type": "spherical", "n_clusters": 2} | 79330 | 2 | 0.00% | 0.2013 | 900 | 2.3826 | 0.00% | 39.70% | 1.90 |
| dbscan | baseline | {"eps": 0.5, "min_samples": 5} | 79330 | 587 | 4.49% | 0.2577 | 860 | 0.8582 | 4.65% | 0.05% | 3.53 |
| dbscan | tuned | {"eps": 1.5, "min_samples": 793} | 79330 | 3 | 5.12% | 0.2805 | 849 | 1.3886 | 5.60% | 3.80% | 3.84 |

Each family has tuned assignments, numeric and categorical profiles, a size chart, and a PCA view under `outputs/clustering/<algorithm>/`; its baseline files are under `outputs/clustering/<algorithm>/baseline/`. Agglomerative's files describe its 2,000-row fitted sample; the other three describe all 79,330 bookings. The application exposes both stages for all four algorithms. For a new booking, K-Means and GMM use native `predict`. The agglomerative GUI assignment takes the nearest fitted sample booking's label; DBSCAN takes the nearest fitted core booking's label only within `eps`, and otherwise returns noise. These fixed-model extensions are documented in `docs/clustering/inference.md`; they do not refit the algorithms. The untuned DBSCAN baseline produces many small groups, so its results are chiefly useful for comparison.

## DBSCAN segments and noise

On the full cohort, the tuned DBSCAN configuration `{"eps": 1.5, "min_samples": 793}` produced 3 clusters and labeled 5.12% of bookings as noise. Noise indicates sparse local neighborhoods under these settings. Membership and original-unit profiles are in `dbscan/cluster_assignments.csv` and `dbscan/cluster_profiles.csv`.

| group | count | percent | median_LeadTime | median_TotalNights | median_Adults | median_Children | median_Babies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Noise | 4060 | 5.1 | 14.0 | 3.0 | 2.0 | 0.0 | 0.0 |
| Cluster 0 | 57340 | 72.3 | 88.0 | 3.0 | 2.0 | 0.0 | 0.0 |
| Cluster 1 | 14689 | 18.5 | 36.0 | 2.0 | 1.0 | 0.0 | 0.0 |
| Cluster 2 | 3241 | 4.1 | 77.0 | 3.0 | 2.0 | 1.0 | 0.0 |

![DBSCAN cluster and noise sizes](dbscan/cluster_sizes.png)

## Selected segmentation and interpretation

The selected full-cohort model is **kmeans** with `{"n_clusters": 2, "n_init": 10}`. Its silhouette is 0.2240 and Davies–Bouldin is 1.9265 on the documented scoring cohort. Selection requires an eligible cluster balance, full-cohort fitting, and a model that can assign an unseen booking using its native prediction method. K-Means and GMM meet the deployment criteria. The tuned hierarchy scores 0.2709 and uses 2,000 fit rows. DBSCAN describes dense segments and noise across the full cohort. Cluster IDs are arbitrary. Internal indices describe the geometry of the chosen representation.

The following profiles use original units and category modes across the full H2 cohort. Read the numeric median alongside the mean in `cluster_numeric_profiles.csv` and all category proportions in `cluster_categorical_profiles.csv` before naming segments.

| cluster | count | percent | median_LeadTime | median_TotalNights | median_Adults | median_Children | median_Babies | top_Meal | top_MarketSegment | top_CustomerType | top_ReservedRoomType |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 55683 | 70.2 | 106.0 | 3.0 | 2.0 | 0.0 | 0.0 | BB (78.5%) | Online TA (52.5%) | Transient (76.4%) | A (76.4%) |
| 1 | 23647 | 29.8 | 13.0 | 2.0 | 1.0 | 0.0 | 0.0 | BB (78.6%) | Online TA (40.2%) | Transient (71.3%) | A (84.8%) |

The clearest observed contrast is lead time: cluster 1 has a median of 13 days and contains 29.8% of bookings, while cluster 0 has a median of 106 days and contains 70.2%. Their median party sizes are 1 and 2 adults, respectively. These are descriptions of the selected partition, not causal explanations or verified customer identities.

![Cluster sizes](cluster_sizes.png)

## PCA visualization and LDA boundary

PCA is fitted to the full transformed matrix **after** clustering feature preprocessing. The first two components explain 26.2% and 17.3% of variance (43.5% together); 8 components reach at least 90%. PCA is used for display, while every clustering model and internal metric uses the full transformed feature space. Visual overlap in two dimensions cannot prove overlap in that full space. See [PCA documentation](https://scikit-learn.org/stable/modules/decomposition.html).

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
