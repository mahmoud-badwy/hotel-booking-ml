
---

## Task A - Regression (ADR): leakage audit

**Prediction point:** a new booking has just been created. Anything that becomes known later (room assignment, amendments, parking, cancellation, check-out) must not be used.

### Direct and indirect leakage risks

| Variable | Risk | Decision |
|---|---|---|
| `ReservationStatus`, `ReservationStatusDate` | Direct: final outcome and its date (equals arrival + nights for check-outs) | Excluded |
| `IsCanceled` | Outcome unknown at booking time | Excluded |
| `AssignedRoomType` | Indirect: assigned at check-in; correlates with price because upgrades change the room | Excluded; `ReservedRoomType` (the customer's choice) is used instead |
| `BookingChanges` | Indirect: counts amendments up to check-in or cancellation | Excluded |
| `RequiredCarParkingSpaces` | Indirect: recorded during the stay | Excluded |
| `TotalOfSpecialRequests` | May be filled in after the booking | Off by default; tested as an ablation |
| `DaysInWaitingList` | Known only after confirmation | Off by default; tested as an ablation |
| `ArrivalDateYear` | Time trend (ADR rises 2015-2017); cannot extrapolate to future years | Used only to compute the weekday; model feature only in an ablation |
| `ADR` | Target | Never used as an input |
| `Company` / `Agent` | IDs may identify repeat customers | Company reduced to a flag; Agent kept as a grouped category (known at booking) |

### Why each selected feature is appropriate

Every selected feature is a field of the booking form or a deterministic function of such fields (dates, stay length, party size, meal, country, market segment, distribution channel, reserved room type, deposit type, customer type, agent, company flag, customer history). All of them exist at the moment the booking is created.

### Procedural leakage (how the workflow is separated)

| Step | How leakage is prevented |
|---|---|
| Row filtering (`ADR <= 0`, `ADR > 1000`) | Fixed rules that learn nothing from the data; applied identically to dev and test |
| Duplicates | Exact duplicates are removed before the split, so identical rows cannot appear in both train and test |
| Train / test split | One shared saved split (seed 42); the test set is locked in code (`PermissionError` unless `allow_test=True`) and untouched in Milestone 1 |
| Feature engineering | Row-wise and stateless (no statistics learned), executed as the first pipeline step |
| Imputation, scaling, one-hot categories, rare-category grouping | Inside the `Pipeline`, so they are fitted only on the training part of each CV fold |
| Cross-validation | Full pipeline re-fitted per fold; validation folds never influence preprocessing |
| Hyperparameter tuning (planned) | `RandomizedSearchCV` on the whole pipeline using the dev set only |
| PCA (planned) | Placed inside the pipeline after the preprocessor, never fitted on the full data |
| Final evaluation (planned) | Test set used once, after the final model is selected |

### Safeguards in the code

- `resolve_features()` raises an error if any forbidden column appears in the input columns or in the feature lists.
- The model receives only the allowed booking-form columns, so forbidden columns cannot reach it.
- Tests: forbidden-column guard (parameterised), test-set lock, scaler statistics computed on training data only, unseen-category handling.
- Sanity check: an R2 close to 1 would indicate leakage; the baseline R2 is 0.675.
