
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

### Planned for Milestone 2

| Experiment | Status |
|---|---|
| Random Forest: baseline + tuned | planned |
| XGBoost: baseline + tuned | planned |
| Third model (KNN or MLP): baseline + tuned | planned |
| Linear Regression / Ridge tuned | planned |
| Log-target (`log1p(ADR)`) comparison | planned |
| Ablations: year, special requests, waiting list | planned |
| PCA with and without, for at least two models | planned |
| Final one-time test-set evaluation of the selected model | planned |
