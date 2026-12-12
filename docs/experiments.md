
---

## Task A - Regression (ADR): experiments

### Protocol (identical for every regression experiment)

- Data: `H2.csv` only, exact duplicates removed (53,428 rows).
- Split: one shared stratified 80/20 split, seed 42 -> 42,742 dev rows and 10,686 test rows.
- Cleaning (rule-based, applied to dev and test alike): drop `ADR <= 0` and `ADR > 1000` -> 41,894 usable dev rows.
- Validation: 5-fold CV (shuffled, seed 42) on the dev set only. The pipeline is re-fitted inside every fold.
- Metrics: MAE, MSE, RMSE, R2 on the original euro scale (CV mean and standard deviation) and training time.
- **The test set is not used in Milestone 1.**

### Milestone 1 - untuned baselines

| Model | Configuration | CV MAE | CV RMSE | CV R2 |
|---|---|---|---|---|
| Dummy (predicts the mean) | default | 30.58 | 39.52 | 0.000 |
| Linear Regression | default (untuned) | 16.01 | 22.51 | 0.675 |

Source: `outputs/regression/baseline_results.csv` (use the exact values from that file if they differ from the rounded values above).

**Interpretation**

- Linear Regression roughly halves the Dummy model's MAE and explains about two thirds of the variance, so the booking-form features carry real price information.
- RMSE is noticeably larger than MAE because ADR has a long right tail; a few expensive bookings dominate the squared error.
- R2 is far from 1 and not suspiciously high, which is consistent with a leakage-free feature set.

Figures (`outputs/regression/`): `adr_distribution.png`, `adr_by_ArrivalDateMonth.png`, `adr_by_ReservedRoomType.png`, `adr_by_MarketSegment.png`, `pred_vs_actual_linear.png`, `residuals_linear.png`.

### Preliminary observations (informal, 3-fold CV; to be repeated properly in Milestone 2)

- An untuned Random Forest (50 trees) improved clearly on the linear baseline (MAE about 11.4, R2 about 0.78).
- Adding `ArrivalDateYear` and `TotalOfSpecialRequests` to the linear model improved it (MAE about 14.7, R2 about 0.72).
These numbers are **not** official results; they only guide the plan below.

### Completed for Milestone 2

All Milestone 2 experiments have been executed on the 5-fold CV dev protocol (`n_train = 41,894`), with results recorded in `outputs/regression/all_results.csv` and `outputs/regression/final_test_results.csv`:

| Model | Config | Representation | CV MAE | CV RMSE | CV R2 |
|---|---|---|---|---|---|
| Dummy (mean) | baseline | original | 30.58 | 39.52 | -0.000 |
| Linear Regression | baseline | original | 16.01 | 22.51 | 0.675 |
| Ridge | baseline | original | 16.01 | 22.51 | 0.675 |
| Ridge | tuned (`alpha=1.0`) | original | 16.01 | 22.51 | 0.675 |
| KNN | baseline | original | 17.47 | 25.31 | 0.590 |
| KNN | tuned (`k=5, p=1, distance`) | original | 15.75 | 23.75 | 0.639 |
| MLP | baseline | original | 13.40 | 19.31 | 0.761 |
| Random Forest | baseline | original | 11.11 | 18.09 | 0.790 |
| Random Forest | tuned (`max_depth=24, max_features=0.7`) | original | 11.42 | 18.04 | 0.792 |
| XGBoost | baseline | original | 12.23 | 18.11 | 0.790 |
| **XGBoost** | **tuned** | **original** | **10.17** | **16.23** | **0.831** |

#### PCA Comparison (95% variance = 39 components from 150 encoded dimensions)

| Model | Original CV MAE / R2 | PCA (95%) CV MAE / R2 |
|---|---|---|
| Ridge | 16.01 / 0.675 | 19.05 / 0.551 |
| KNN | 17.47 / 0.590 | 18.52 / 0.540 |
| MLP | 13.40 / 0.761 | 14.83 / 0.708 |

#### Final One-Time Test Evaluation (`n_test = 10,456`)

- **Selected model:** `xgboost` (tuned)
- **Test MAE:** `9.559` EUR/night
- **Test MSE:** `223.391`
- **Test RMSE:** `14.946` EUR/night
- **Test R2:** `0.8582`

Additional Milestone 2 figures (`outputs/regression/`): `model_comparison.png`, `pca_explained_variance.png`, `pred_vs_actual_final.png`, `residuals_final.png`.
