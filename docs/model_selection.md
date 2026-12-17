
---

## Task A - Regression (ADR): model selection

### Selection criterion (stated before running the experiments)

1. Primary: **lowest mean cross-validated MAE** on the dev set (MAE is in euros per night and robust to the long ADR tail).
2. Reported alongside: RMSE, MSE, R2, CV standard deviation and training time.
3. If two models are within one standard error of each other, choose the **simpler or faster** model.
4. Only the selected model is evaluated on the test set, **once**.

### Candidate models

| Model | Family | Scaling needed | Baseline (untuned) | Tuned | Notes |
|---|---|---|---|---|---|
| Dummy (mean) | Reference | no | done | n/a | Sanity floor |
| Linear Regression | Linear | yes | **done** | planned (Ridge) | Interpretable baseline |
| Random Forest | Ensemble (bagging) | no | planned | planned | Required ensemble model |
| XGBoost | Ensemble (boosting) | no | planned | planned | Strong tabular default |
| KNN or MLP | Distance / neural | yes | planned | planned | Also used for the PCA comparison |

Every selected model must have both a baseline and a tuned result in Milestone 2.

### Tuning plan

- Method: `RandomizedSearchCV` (Optuna optional for XGBoost) on the full pipeline, 5-fold CV on the dev set.
- Optimisation metric: negative MAE.
- Search spaces will be documented in `configs/tuning.yaml` and in the report.
- Best configurations are stored with the results and in the artifact metadata.

### Deployment

- The selected pipeline (preprocessing + model) is saved with `joblib` in `artifacts/regression/` together with a metadata JSON.
- The application and the CLI load it for ADR prediction and never retrain at start-up.
- Model files are not committed or zipped; they are regenerated with `python main.py train --task regression --model <name>`.

### Current status (Milestone 2 — Complete)

- All candidate models (`dummy`, `linear`, `ridge`, `knn`, `mlp`, `random_forest`, `xgboost`) were evaluated using 5-fold CV on the dev set, with `ridge`, `knn`, `random_forest`, and `xgboost` hyperparameter-tuned via `RandomizedSearchCV` (`configs/tuning.yaml`).
- **Selected final model:** `xgboost` (tuned) — lowest CV MAE (`10.166` EUR/night, CV RMSE `16.235`, CV R2 `0.8311`).
- **One-time test set result (`n=10,456`):** MAE `9.559` EUR/night, RMSE `14.946` EUR/night, R2 `0.8582`.
- Saved inference artifact: `artifacts/regression/final_model.joblib` (loaded by `src/regression/predict.py` and `python main.py predict --task regression`).
