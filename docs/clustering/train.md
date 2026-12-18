# `src/clustering/train.py`

`run` is the project CLI's clustering entry point. It validates configuration, loads H2, audits it, makes an independent clustering representation, fits preprocessing, samples reproducible row IDs, and searches the four model families. It refits baseline and tuned estimators, compares them on the common cohort, selects a pipeline for new bookings, and writes the profiles, figures, and report.

K-Means, GMM, and DBSCAN final models fit all H2 rows. Agglomerative models fit the fixed search subset. Final internal scores use the common scoring cohort and fixed silhouette subset, with DBSCAN noise excluded from both metrics. The selected and DBSCAN assignment files record original zero-based row positions.

The run saves fitted K-Means and GMM pipelines, a hierarchy estimator, the fitted preprocessor and display PCA under ignored `artifacts/clustering/`. A hierarchy has no native `predict` method for new rows; its saved artifact is for inspection and reproduction. The run does not use or modify supervised task code or their saved split.
