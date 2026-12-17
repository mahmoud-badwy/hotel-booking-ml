# `src/clustering/preprocessing.py`

`build_preprocessor` returns a fitted-on-run scikit-learn `ColumnTransformer`. Numeric inputs use median imputation, `log1p` to compress long tails, standard scaling so units are comparable, and clipping to ±3 to limit the effect of rare extreme values. Categorical inputs receive a `Missing` category and one-hot encoding; unseen categories are ignored. The result is a finite dense matrix used by all three algorithm families.

The same fitted preprocessor is applied to the search subset and full-data models. It is saved under `artifacts/clustering/`. That full-data fit is acceptable for descriptive clustering, but it must never be reused as a learned feature transformer inside supervised cross-validation. One-hot features are not separately scaled, so rare categories do not receive large inverse-frequency weights.
