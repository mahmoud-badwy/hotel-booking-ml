# `src/clustering/report.py`

`write_report` creates `outputs/clustering/CLUSTERING_REPORT.md` from the current run's quality counts, search table, final comparison, chosen profiles, PCA variance and manifest. It reports all three families before and after tuning, exact fit sizes and scoring scope, feature choices, leakage risks, method limitations and references. The experiment table and cluster profiles are populated from measured data, so the report cannot silently present an unrun candidate as a measured result.

The report states why LDA is excluded from genuinely unsupervised clustering. It records DBSCAN only as an unrun alternative and identifies the algorithm actually selected by the current metrics. Rerun the CLI after changing code or configuration to regenerate the report and related tables together.
