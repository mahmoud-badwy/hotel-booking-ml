## Task A - Regression (ADR): architecture

**Goal:** predict the Average Daily Rate (`ADR`) of a new booking from the information on the booking form.

### Data flow

```
data/raw/H2.csv
   -> src/data/loader.py        strip text columns, "NULL" -> NaN, optional duplicate removal
   -> src/data/split.py         ONE shared stratified 80/20 split (seed 42), saved in data/splits/
   -> src/regression/data.py    keep dev rows only, drop ADR <= 0 and ADR > 1000, keep allowed input columns
   -> src/regression/pipeline.py  Pipeline = [preprocessor] + [model]   (optional log1p target)
   -> src/regression/evaluate.py  5-fold CV on dev: MAE, MSE, RMSE, R2
   -> outputs/regression/       tables + figures (committed)
   -> artifacts/regression/     fitted pipelines (*.joblib) + metadata (NOT committed)
```

### Modules

| Path | Responsibility |
|---|---|
| `configs/regression.yaml` | Prediction point, allowed input columns, forbidden columns, feature lists, cleaning rules, ablation switches |
| `src/features/regression_features.py` | Row-wise, stateless features: `total_nights`, `total_guests`, `has_children`, `has_agent`, `has_company`, `is_domestic`, `arrival_weekday` |
| `src/preprocessing/regression_preprocessing.py` | `ColumnTransformer` (impute, log1p, scale, one-hot) and the **leakage guard** |
| `src/regression/data.py` | Cleaning rules and dev/test access; the test set is locked unless `allow_test=True` |
| `src/regression/models/__init__.py` | Model registry: `dummy`, `linear`, `ridge`, `random_forest`, `xgboost` |
| `src/regression/pipeline.py` | Builds preprocessing + model as one object |
| `src/regression/evaluate.py` | Metrics, cross-validation, results-table columns |
| `src/regression/plots.py` | EDA and diagnostic figures |
| `src/regression/train.py` | Milestone 1 workflow (baselines + saved artifacts) |
| `src/artifacts/saver.py`, `loader.py` | Save / load fitted pipelines with a metadata JSON (input columns, seed, library versions, CV metrics) |
| `tests/test_regression.py` | 21 tests: leakage guard, cleaning, features, preprocessing, pipeline, artifacts |

### Design decisions

- The saved object is the **whole pipeline** (preprocessing + model), so inference applies exactly the same steps as training.
- Preprocessing steps that learn from data (median, scaler, one-hot categories) live inside the pipeline and are re-fitted inside every CV fold.
- Models are added through the registry, so tuning, PCA and new models plug in without changing the pipeline code.
