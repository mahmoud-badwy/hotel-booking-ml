# `tests/test_clustering.py`

These focused unit tests check that changing outcome fields cannot alter clustering features, invalid numeric counts are rejected, and unseen categories transform to finite values. The tests exercise K-Means, agglomerative clustering, and GMM on a small synthetic example. The DBSCAN tests verify that weighted fitting preserves labels for repeated vectors and that noise is excluded from the internal scores. Run them with `python -m unittest discover -s tests -p test_clustering.py -v`.

The end-to-end CLI run is the additional integration check: it verifies that the real H2 schema, full preprocessing, parameter search, saved artifacts and generated report work together. Regression and classification tests are separate and their source is unchanged.
