# `src/clustering/train.py`

`run` is the project CLI's clustering entry point. It validates configuration, loads H2, audits it, makes an independent clustering representation, fits preprocessing, samples reproducible row IDs, executes the three grid searches, refits baseline and tuned estimators, compares them on the common cohort, chooses a full-cohort tuned result, generates profiles/figures and writes a measured report.

K-Means and GMM final models fit all H2 rows. Agglomerative models fit the fixed search subset and are reported as such. All final internal scores use the common search cohort and fixed silhouette subset; this makes metrics comparable while disclosing the difference in fit sizes. The selected assignment file records original zero-based row positions.

The run saves fitted K-Means and GMM pipelines, a hierarchy estimator, the fitted preprocessor and display PCA under ignored `artifacts/clustering/`. A hierarchy has no native `predict` method for new rows; its saved artifact is for inspection and reproduction. The run does not use or modify supervised task code or their saved split.
