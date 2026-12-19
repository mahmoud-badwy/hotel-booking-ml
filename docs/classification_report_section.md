# Task B: City Hotel cancellation classification

We predict `IsCanceled` for all H2 bookings at booking entry. The team removed 25,902 exact duplicate rows from 79,330 before making the saved split: 42,742 development rows and 10,686 historical holdout rows. We use the original 18-field P1 policy. Its field-by-field reasons and availability assumptions are in [the feature audit](../outputs/classification/rework/feature_audit.csv). The CSV is a later snapshot; initial booking-entry values of mutable fields cannot be proved from it. We exclude final status, assigned room, booking changes and other future or outcome-dependent fields.

## Leakage Audit

`IsCanceled`, `ReservationStatus` and `ReservationStatusDate` reveal the answer directly. `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `ADR`, parking and special-request totals can reflect later activity and are excluded. `DepositType` and `Country` are used only in development sensitivity checks because their booking-entry values are uncertain. The deployed P1 fields are plausible request or prior-history values, but the later CSV snapshot cannot prove their exact booking-entry values. The full decision and reason for every original column is in the feature audit. Imputation, category grouping, scaling, PCA/LDA and model fitting are learned separately within each CV training fold. Search and model selection use development folds; the historical holdout is scored after selection. Earlier work inspected that holdout, so it is not an independent final test.

The same five stratified seed-42 folds evaluate all nine configurations. Numeric values use median imputation and scaling. Categories use `Unknown` imputation and one-hot encoding. Categories seen fewer than 50 times are grouped within each fold so rare agent IDs are less useful for memorizing rows. All fitting stays inside the pipeline. Three library-default baselines remain unchanged as the required references. Search tunes the other settings by F1. Within one fold standard deviation of the highest F1, it chooses the smallest training-to-validation F1 gap among candidates meeting both 0.05 gap limits when possible. The final model has the highest development CV F1 among the selected configurations. No threshold tuning or new model family was added.

| Configuration | Train F1 | CV F1 | F1 gap | Historical F1 | Train AUC | CV AUC | AUC gap | Historical AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR baseline | 0.3626 | 0.3615 | 0.0012 | 0.3570 | 0.7455 | 0.7427 | 0.0029 | 0.7364 |
| DT baseline | 0.9790 | 0.4921 | **0.4868** | 0.4944 | 0.9996 | 0.6362 | **0.3634** | 0.6392 |
| RF baseline | 0.9791 | 0.5075 | **0.4715** | 0.5032 | 0.9987 | 0.7585 | **0.2402** | 0.7638 |
| LR tuned | 0.5749 | 0.5736 | 0.0013 | 0.5672 | 0.7450 | 0.7426 | 0.0024 | 0.7363 |
| DT tuned | 0.5877 | 0.5832 | 0.0045 | 0.5765 | 0.7601 | 0.7474 | 0.0127 | 0.7494 |
| RF tuned | 0.5941 | **0.5909** | 0.0032 | **0.5845** | 0.7812 | 0.7617 | 0.0195 | 0.7638 |
| LR PCA | 0.5702 | 0.5695 | 0.0007 | 0.5616 | 0.7397 | 0.7383 | 0.0014 | 0.7299 |
| DT PCA | 0.5745 | 0.5611 | 0.0134 | 0.5534 | 0.7450 | 0.7253 | 0.0197 | 0.7228 |
| LR LDA | 0.5678 | 0.5660 | 0.0019 | 0.5580 | 0.7359 | 0.7330 | 0.0029 | 0.7276 |

LR rows are same-protocol references; the teammate owns the LR work. Our model work is DT, RF and DT PCA, plus shared classification preparation, evaluation and GUI integration. Baseline DT and RF overfit strongly, as the gaps show. They must remain untuned baselines. Every tuned or reduced configuration has both measured gaps below 0.05. This is overfitting control under this retrospective CV protocol, not a guarantee for future bookings.

The selected RF uses 200 trees, maximum depth 14, minimum leaf size 40, 65% bootstrap sampling, 20% feature sampling and balanced class weights. Compared with the prior selected RF, its CV F1 changed from 0.5974 to 0.5909 while its F1 gap fell from 0.0378 to 0.0032 and ROC-AUC gap is 0.0195. Historical F1 is 0.5845. The CV-to-historical differences are 0.0064 F1 and 0.0021 ROC-AUC. The holdout had been inspected before this run, so it is **not an independent test** and cannot prove future performance.

PCA and LDA stay as required experiments. The reduced models do not beat their original tuned versions on CV F1. Full precision, recall, accuracy, PR-AUC, confusion counts, settings, times, component counts and explained variance are in [final_results.csv](../outputs/classification/rework/final_results.csv). The 18-field GUI loads the saved complete pipeline and does not retrain for prediction. All six tuned/reduced settings, complete search spaces and fold scores are saved in `outputs/classification/rework/`.

![RF learning curve](../outputs/classification/RF_tuned_learning_curve.png)

![RF maximum-depth validation curve](../outputs/classification/RF_tuned_max_depth_curve.png)

![Selected RF confusion matrix](../outputs/classification/rework/confusion_matrix_RF_tuned.png)
