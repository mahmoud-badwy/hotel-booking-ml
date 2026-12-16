# `tests/test_clustering.py`

These focused unit tests check that changing outcome fields cannot alter clustering features, invalid numeric counts are rejected, unseen categories transform to finite values, and all three algorithm/search families return sensible clusters on a small synthetic example. Run them with `python -m unittest discover -s tests -p test_clustering.py -v`.

The end-to-end CLI run is the additional integration check: it verifies that the real H2 schema, full preprocessing, parameter search, saved artifacts and generated report work together. Regression and classification tests are separate and their source is unchanged.
