# `src/clustering/train.py`

`run` is the project CLI's clustering entry point. It validates configuration, loads H2, audits it, makes an independent clustering representation, fits preprocessing, samples reproducible row IDs, and searches the four model families. It refits baseline and tuned estimators, compares them on the common cohort, selects a pipeline for new bookings, and writes the profiles, figures, and report.

K-Means, GMM, and DBSCAN final models fit all H2 rows. Agglomerative models fit the fixed search subset. Final internal scores use the common scoring cohort and fixed silhouette subset, with DBSCAN noise excluded from both metrics. The selected and DBSCAN assignment files record original zero-based row positions.

The run writes tuned assignments, numeric and categorical profiles, a size chart, and PCA view under `outputs/clustering/<algorithm>/` for all four families. Baseline files are under `outputs/clustering/<algorithm>/baseline/`. The agglomerative files describe its 2,000-row fit sample; the others describe the full H2 cohort. A baseline with many groups shows its largest groups and noise in the size chart, while its CSV retains every group. The selected model files at the top of `outputs/clustering/` remain available.

It saves fitted K-Means and GMM prediction pipelines, the hierarchy estimator, the fitted preprocessor, and display PCA under ignored `artifacts/clustering/`. It also saves explicit agglomerative and DBSCAN new-booking assigners, documented in [inference.md](inference.md). The run does not use or modify supervised task code or their saved split.
