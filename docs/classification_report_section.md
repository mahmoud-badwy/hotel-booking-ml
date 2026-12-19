# Classification report section: H2 IsCanceled

## Prediction point, data, and assumption

Prediction is made when a booking enters the PMS. P1 uses 18 booking-request and prior-history fields. We assume recorded mutable fields match their initial values. The source paper says many values were captured about one day before arrival; this CSV cannot prove entry-time values. A prospective PMS snapshot is needed.

H2 has 79,330 rows and 31 source columns. The team deduplicated 25,902 exact rows, then saved a stratified seed-42 split: 42,742 development and 10,686 historical holdout rows. There are no exact duplicates within development or crossing development to holdout. Identical rows may still represent genuine separate bookings. Cancellation rate changes from 41.73% to 30.04% after deduplication. The holdout was inspected in earlier work, so it is not an untouched independent test.

## All 31 source columns

| Column | Meaning | Decision | Reason | Category |
|---|---|---|---|---|
| IsCanceled | Final cancellation target | excluded | This is the answer | target |
| LeadTime | Days from booking entry to arrival | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| ArrivalDateYear | Arrival year | excluded | Historical arrival year is unsuitable for future-year requests | generalization concern |
| ArrivalDateMonth | Arrival month | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| ArrivalDateWeekNumber | Arrival week | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| ArrivalDateDayOfMonth | Arrival day | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| StaysInWeekendNights | Weekend nights requested | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| StaysInWeekNights | Weekday nights requested | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Adults | Adult guests | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Children | Child guests | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Babies | Infant guests | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Meal | Meal package | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Country | Country of origin | P3 only | Nationality may be corrected at check-in | not available at prediction point |
| MarketSegment | Market segment | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| DistributionChannel | Booking channel | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| IsRepeatedGuest | Repeat guest flag | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| PreviousCancellations | Earlier canceled bookings | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| PreviousBookingsNotCanceled | Earlier uncanceled bookings | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| ReservedRoomType | Room type requested | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| AssignedRoomType | Room type ultimately assigned | excluded | Recorded value may include later booking activity | indirect leakage |
| BookingChanges | Later booking amendments | excluded | Recorded value may include later booking activity | indirect leakage |
| DepositType | Deposit status derived from transactions | P2 only | Paper derives deposit from transactions up to arrival/cancellation | indirect leakage |
| Agent | Travel agency ID | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Company | Company ID | excluded | NULL/not applicable in 94.8% of deduplicated records | missingness |
| DaysInWaitingList | Time spent awaiting confirmation | excluded | Recorded value may include later booking activity | indirect leakage |
| CustomerType | Customer type | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| ADR | Average daily rate | excluded | Recorded value may include later booking activity | indirect leakage |
| RequiredCarParkingSpaces | Parking requests | excluded | Recorded value may include later booking activity | indirect leakage |
| TotalOfSpecialRequests | Special requests | excluded | Recorded value may include later booking activity | indirect leakage |
| ReservationStatus | Final reservation state | excluded | Final outcome or its date | direct leakage |
| ReservationStatusDate | Date final state set | excluded | Final outcome or its date | direct leakage |

P2 adds DepositType only for sensitivity. The paper calculates it from payments up to arrival or cancellation. P3 adds Country only for sensitivity. The paper says nationality may be corrected at check-in. Neither is deployed. Company is NULL/not applicable in 95.35% of raw H2 and 94.79% after deduplication. The paper says NULL can mean not applicable.

Original data paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/ . PDF Sections 4, 6, 8 and 16 define the task and leakage review.

## Preprocessing and methods

The stateless cleaner strips text, formats Agent IDs, and selects the policy columns. A pipeline learns numeric medians and StandardScaler values and categorical Unknown imputation and one-hot categories inside each training fold. Median handles missing numbers. Scaling helps LR, PCA and LDA. One-hot avoids a false order between categories. Unknown categories are ignored at prediction. No feature is engineered.

The user owns Decision Tree (DT), Random Forest (RF), DT PCA and the shared workflow. The teammate owns Logistic Regression (LR). The LR rows here are same-protocol reference measurements, not the teammate's saved numbers or the user's model contribution. See outputs/classification/lr_protocol_note.md. Each family has an untuned baseline and a tuned setting. F1 balances missed cancellations and false alarms better than accuracy alone. Five shuffled stratified folds with seed 42 are shared by every configuration. Search uses F1. LR and reduced configurations use GridSearchCV; DT and RF use RandomizedSearchCV with 30 and 15 trials. The chosen settings are fitted on full development data after search. CV on the chosen settings is optimistic because the same folds selected them.

## Search spaces and best settings

Full parameter values are in search_spaces.json; every candidate is in the matching tuning_results CSV.

| Configuration | Method | Candidates | Best setting |
|---|---|---:|---|
| LR_baseline | baseline | 1 | sklearn defaults stated in source |
| DT_baseline | baseline | 1 | sklearn defaults stated in source |
| RF_baseline | baseline | 1 | sklearn defaults stated in source |
| LR_tuned | grid | 10 | C=0.1, class_weight=balanced |
| DT_tuned | random | 30 | min_samples_split=20, min_samples_leaf=1, max_depth=8, criterion=entropy, class_weight=balanced |
| RF_tuned | random | 15 | n_estimators=100, min_samples_leaf=10, max_features=0.3, max_depth=20, class_weight=balanced |
| LR_PCA | grid | 9 | C=10, PCA n_components=0.99 |
| DT_PCA | grid | 12 | max_depth=8, min_samples_leaf=20, PCA n_components=0.99 |
| LR_LDA | grid | 5 | C=0.1 |

## Nine measured configurations

| Configuration | Ownership | CV F1 | CV std | Historical F1 | Precision | Recall | ROC-AUC | PR-AUC | Components |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR_baseline | LR reference run - teammate owns LR | 0.3655 | 0.0072 | 0.3625 | 0.6394 | 0.2530 | 0.7397 | 0.5510 | 260 |
| DT_baseline | user owns DT/RF | 0.4932 | 0.0048 | 0.4976 | 0.4989 | 0.4963 | 0.6428 | 0.4042 | 260 |
| RF_baseline | user owns DT/RF | 0.5040 | 0.0038 | 0.4981 | 0.5807 | 0.4361 | 0.7617 | 0.5757 | 260 |
| LR_tuned | LR reference run - teammate owns LR | 0.5745 | 0.0012 | 0.5675 | 0.4533 | 0.7586 | 0.7377 | 0.5450 | 260 |
| DT_tuned | user owns DT/RF | 0.5846 | 0.0026 | 0.5804 | 0.4821 | 0.7290 | 0.7477 | 0.5309 | 260 |
| RF_tuned | user owns DT/RF | 0.5974 | 0.0028 | 0.5933 | 0.4981 | 0.7336 | 0.7797 | 0.6107 | 260 |
| LR_PCA | LR reference run - teammate owns LR | 0.5678 | 0.0019 | 0.5624 | 0.4491 | 0.7520 | 0.7310 | 0.5381 | 45 |
| DT_PCA | user owns DT/RF | 0.5625 | 0.0028 | 0.5537 | 0.4626 | 0.6894 | 0.7217 | 0.5271 | 45 |
| LR_LDA | LR reference run - teammate owns LR | 0.5673 | 0.0031 | 0.5613 | 0.4545 | 0.7336 | 0.7312 | 0.5323 | 1 |

The full final_results.csv gives all six metrics, CV means and standard deviations, accuracy, confusion counts, settings, preprocessing, representation, tune time and fit time. Every classifier uses its default 0.5 threshold. The holdout did not select the features, settings, threshold or model.

## PCA and LDA

PCA acts on the imputed, scaled, one-hot matrix. PCA is refitted inside each CV fold. The full-development variance curve is descriptive. Binary LDA allows only classes minus one = one component. LR and DT are compared before and after PCA; LR is also compared with LDA.

| Variance target | Components |
|---:|---:|
| 90% | 18 |
| 95% | 26 |
| 99% | 45 |

The chosen reduction counts and variance are in final_results.csv. Lower reduced scores are retained. LDA's reported 1.0 is class-discriminant variance by construction with one binary component, not PCA-style input variance kept. DT PCA selected 0.99, the highest threshold in its grid: 45 components and 99.02% explained input variance.

## Feature-policy sensitivity on development only

| Policy | CV F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| P1 | 0.5974 | 0.5013 | 0.7392 | 0.7763 | 0.6101 |
| P2 | 0.6000 | 0.5043 | 0.7405 | 0.7809 | 0.6243 |
| P3 | 0.6471 | 0.5291 | 0.8329 | 0.8385 | 0.6811 |

RF settings found on P1 stay fixed for P2 and P3. The P1 result is reused. P2 and P3 are never evaluated on the holdout. P2 and P3 score higher in CV (0.6000 and 0.6471 versus 0.5974), but DepositType and Country timing is unverified. Higher F1 does not establish booking-entry availability.

## Selection and leakage audit

RF_tuned has the highest development CV mean F1 (0.5974) after regularization. Its saved full pipeline is loaded for inference, without retraining. The RF search first finds the top CV F1, then considers settings within one fold standard deviation of it. It chooses the largest minimum leaf and then fewer trees. This lowers the fold training-to-validation F1 gap from 0.0635 to 0.0378 and approximately halves fit time. CV F1 falls by 0.0018. The remaining gap is still evidence of some overfitting.

Direct leakage: IsCanceled, ReservationStatus and ReservationStatusDate reveal the final outcome. Indirect leakage: AssignedRoomType, BookingChanges, DaysInWaitingList, ADR, deposit payments, parking and request totals may contain later activity. Country may change at check-in. P1 stay, guest, meal, channel and room fields are assumed to reflect the initial request; this remains unproved. Previous booking counts concern earlier bookings. Agent identifies the booking agency. LeadTime and planned arrival date are known at entry. Imputation, scaling, one-hot, PCA/LDA and search are fit within development folds. The holdout is read only after model selection.

## Figures and measured takeaways

![target_balance.png](../outputs/classification/rework/target_balance.png)
Development has 12,839 cancellations among 42,742 rows (30.04%).

![lead_time_histogram.png](../outputs/classification/rework/lead_time_histogram.png)
LeadTime reaches 629 days and has skew 1.566.

![cancellation_by_MarketSegment.png](../outputs/classification/rework/cancellation_by_MarketSegment.png)
Undefined has the highest observed MarketSegment cancellation rate: 100.00% across 2 development rows.

![cancellation_by_DistributionChannel.png](../outputs/classification/rework/cancellation_by_DistributionChannel.png)
Undefined has the highest observed DistributionChannel cancellation rate: 100.00% across 2 development rows.

![cancellation_by_CustomerType.png](../outputs/classification/rework/cancellation_by_CustomerType.png)
Transient has the highest observed CustomerType cancellation rate: 32.42% across 35746 development rows.

![cancellation_by_ArrivalDateMonth.png](../outputs/classification/rework/cancellation_by_ArrivalDateMonth.png)
April has the highest observed ArrivalDateMonth cancellation rate: 34.89% across 4018 development rows.

![cv_f1_comparison.png](../outputs/classification/rework/cv_f1_comparison.png)
RF_tuned has the highest development mean F1 among the selected settings, 0.5974.

![pca_variance.png](../outputs/classification/rework/pca_variance.png)
PCA reaches 90%, 95% and 99% variance with 18 components, 26 components, 45 components.

![importance_DT_tuned.png](../outputs/classification/rework/importance_DT_tuned.png)
The largest fitted DT_tuned importance is categorical__Agent_9: 0.2945.

![importance_RF_tuned.png](../outputs/classification/rework/importance_RF_tuned.png)
The largest fitted RF_tuned importance is numeric__LeadTime: 0.2063.

![roc_curves.png](../outputs/classification/rework/roc_curves.png)
Selected RF_tuned historical ROC-AUC is 0.7797.

![pr_curves.png](../outputs/classification/rework/pr_curves.png)
Selected RF_tuned historical PR-AUC is 0.6107.

![confusion_matrix_DT_baseline.png](../outputs/classification/rework/confusion_matrix_DT_baseline.png)
DT_baseline: TN=5876, FP=1600, FN=1617, TP=1593 on the historical holdout.

![confusion_matrix_RF_baseline.png](../outputs/classification/rework/confusion_matrix_RF_baseline.png)
RF_baseline: TN=6465, FP=1011, FN=1810, TP=1400 on the historical holdout.

![confusion_matrix_DT_tuned.png](../outputs/classification/rework/confusion_matrix_DT_tuned.png)
DT_tuned: TN=4962, FP=2514, FN=870, TP=2340 on the historical holdout.

![confusion_matrix_RF_tuned.png](../outputs/classification/rework/confusion_matrix_RF_tuned.png)
RF_tuned: TN=5103, FP=2373, FN=855, TP=2355 on the historical holdout.

![confusion_matrix_DT_PCA.png](../outputs/classification/rework/confusion_matrix_DT_PCA.png)
DT_PCA: TN=4905, FP=2571, FN=997, TP=2213 on the historical holdout.

![confusion_matrix_LR_baseline.png](../outputs/classification/rework/confusion_matrix_LR_baseline.png)
LR_baseline: TN=7018, FP=458, FN=2398, TP=812 on the historical holdout. LR reference run.

![confusion_matrix_LR_tuned.png](../outputs/classification/rework/confusion_matrix_LR_tuned.png)
LR_tuned: TN=4539, FP=2937, FN=775, TP=2435 on the historical holdout. LR reference run.

![confusion_matrix_LR_PCA.png](../outputs/classification/rework/confusion_matrix_LR_PCA.png)
LR_PCA: TN=4515, FP=2961, FN=796, TP=2414 on the historical holdout. LR reference run.

![confusion_matrix_LR_LDA.png](../outputs/classification/rework/confusion_matrix_LR_LDA.png)
LR_LDA: TN=4650, FP=2826, FN=855, TP=2355 on the historical holdout. LR reference run.

## Limits

The historical holdout was inspected before this work. Deduplication changes class balance. Mutable fields may have changed after creation. CV after search is optimistic. The dataset spans 2015-2017 and may not represent future bookings. Independent entry-time data would be needed to verify deployment performance.

Always predicting not canceled would be correct for 7,476 of 10,686 holdout bookings (accuracy 0.6996). RF_tuned accuracy is 0.6971, slightly lower. Always predicting canceled gives F1 0.4620. F1 tuning selected balanced class weights for all three tuned families, increasing cancellation recall while trading some accuracy.
The team removed 25,902 exact duplicates: 79,330 raw rows became 53,428. Cancellation rate changed from 41.73% to 30.04%. Identical rows may still be real separate bookings.
DT PCA selected the top grid threshold, 0.99, giving 45 components and 99.02% input variance. LDA's explained-variance value of 1.0 does not mean it kept all input variance.
Tuned CV scores are slightly optimistic because each search chose settings on the same folds used to report the best estimator's CV scores.

The repo's reports/final/ and reports/milestone_1/ contain only .gitkeep. The team report should be placed in reports/final/ by the report owner; this section is ready to insert. No report file was invented.

