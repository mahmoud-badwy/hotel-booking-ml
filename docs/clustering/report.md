# `src/clustering/report.py`

`write_report` creates `outputs/clustering/CLUSTERING_REPORT.md` from the current run's settings, quality counts, comparison, cluster profiles, PCA variance, and manifest. It reports all four families before and after tuning, exact fit sizes and scoring scope, feature choices, leakage risks, method limitations, and references.

The report states why LDA is excluded from unsupervised clustering. It includes DBSCAN's measured clusters and noise share and identifies the selected full-cohort pipeline for assigning new bookings. Rerun the CLI after changing code or configuration to regenerate the report and related tables together.
