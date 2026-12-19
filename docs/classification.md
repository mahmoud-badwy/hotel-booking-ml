# City Hotel cancellation prediction | Classification report

Historical classification write-up. Current P1 experiments are in [classification_report_section.md](classification_report_section.md).

**The tuned Random Forest ranked first on grouped development F1. Its precision is weak.** All holdout figures below come from previously inspected records. Fresh independent performance is BLOCKED.

## Population and preparation

Predict IsCanceled at entry for the full range of booking types, including arrival-day bookings and no-shows. After trimming text and removing 25,902 exact repeated rows, 53,428 distinct snapshots remain from 79,330 City Hotel records. Deduplication reduces the positive share and can discard genuine identical group bookings. Our estimates weight distinct snapshots equally. Results describe this population.

The supplied stratified split assigns 42,742 records (12,839 positives) to development and 10,686 (3,210 positives) to historical evaluation. Five seed-42 folds keep each reconstructed entry date together within development. The same validation folds are used to tune and compare, so selection can make CV estimates optimistic. The shared holdout is random and can contain related records.

Development LeadTime has median 50 days, skew 1.57 and 1,366 observations outside the 1.5 IQR fences. ADR reaches 5,400 with skew 29.20. Flags identify extremes, not automatic errors. Keep 122 zero-guest and 229 zero-night records because later edits can change those fields. Two Children and five Country entries are missing. Agent and Company have 4,464 and 40,527 normalized nulls, often inapplicable by source definition. None is needed by this model. All required fields are complete. Reject malformed model inputs. See eda/summary.csv, category_counts.csv and three PNGs.

## Leakage audit

H2 contains mutable snapshots. Only use reconstructed entry year, month, weekday and the prior-profile flag. Use the actual entry date in the app. The date reconstruction assumes arrival and LeadTime refer to the same schedule. See [field decisions and historical checks](Leakage.md) for all 31 fields and residual risks. The previous narrow task included just 996 positives before its development purge. Its archived forest F1 of 0.1488 applies only to its late cohort. The broader objective needs no active-day filter. Confirm the point and assumptions with the team for the combined report.

## Models and selection

Scale year and repeat flag, one-hot encode month and weekday, and keep dummy indicators at 0/1. This standardizes numeric magnitudes for logistic fitting and gives the same representation to the trees. PCA consequently weights standardized variables more than individual rare indicators. All learning happens inside pipelines.

| Family | Fixed baseline | Grid including baseline | Best by mean positive F1 |
|---|---|---|---|
| Logistic regression | C 1 | C 0.1, 1, 10 | C 0.1, balanced |
| Random forest | 50 trees, unlimited depth | 50 or 100 trees, unlimited or 8 levels | 50, depth 8, balanced |
| Decision tree | unlimited depth, leaf 1 | unlimited, 4 or 8 levels, leaf 1 or 10 | depth 4, leaf 1, balanced |

Each grid crosses the listed settings with unweighted and balanced classes. Baselines use no class weighting. The forest starts at 50 trees to limit compute. Logistic uses max_iter 1000. GridSearchCV made (6 + 8 + 12) × 5 = 130 validation fits, then refit winners. Baseline fold results reuse the matching grid row. Full-development baselines are fitted separately. Each search CSV records fold metrics, ranks and fit times. search_seconds includes refit and is shared by the two rows of each family. fit_seconds measures one full fit.

F1 balances finding cancellations with avoiding false alerts. Unweighted accuracy favors the majority. Use the highest tuned original-space mean F1 with fixed family order for ties. Apply the same class decision to all candidates, predicting 1 above 0.5. The dummy majority rule has zero F1. Average precision (AP) summarizes the precision-recall curve. All CSV standard deviations use the five fold scores.

## Development comparison

| model | configuration | accuracy | precision | recall | f1 | f1_std | roc_auc | average_precision | fit_seconds |
|---|---|---|---|---|---|---|---|---|---|
| logistic | baseline | 0.6999 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5315 | 0.3161 | 0.0832 |
| logistic | tuned | 0.4769 | 0.3144 | 0.6295 | 0.4187 | 0.0080 | 0.5321 | 0.3163 | 0.0847 |
| random_forest | baseline | 0.6974 | 0.3935 | 0.0144 | 0.0277 | 0.0089 | 0.5500 | 0.3277 | 1.5603 |
| random_forest | tuned | 0.4402 | 0.3252 | 0.8060 | 0.4633 | 0.0098 | 0.5500 | 0.3276 | 0.5150 |
| decision_tree | baseline | 0.6974 | 0.3828 | 0.0129 | 0.0249 | 0.0071 | 0.5496 | 0.3269 | 0.0998 |
| decision_tree | tuned | 0.4354 | 0.3234 | 0.8086 | 0.4606 | 0.0223 | 0.5575 | 0.3285 | 0.0729 |

## Previously inspected holdout

| model | configuration | representation | accuracy | precision | recall | f1 | roc_auc | average_precision | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic | baseline | original | 0.6996 | 0.0000 | 0.0000 | 0.0000 | 0.5383 | 0.3181 | 7476 | 0 | 3210 | 0 |
| logistic | tuned | original | 0.4672 | 0.3201 | 0.6882 | 0.4369 | 0.5381 | 0.3178 | 2783 | 4693 | 1001 | 2209 |
| random_forest | baseline | original | 0.7039 | 0.6386 | 0.0330 | 0.0628 | 0.5884 | 0.3756 | 7416 | 60 | 3104 | 106 |
| random_forest | tuned | original | 0.4388 | 0.3309 | 0.8492 | 0.4762 | 0.5851 | 0.3687 | 1963 | 5513 | 484 | 2726 |
| decision_tree | baseline | original | 0.7045 | 0.6733 | 0.0315 | 0.0601 | 0.5890 | 0.3756 | 7427 | 49 | 3109 | 101 |
| decision_tree | tuned | original | 0.4156 | 0.3244 | 0.8735 | 0.4731 | 0.5638 | 0.3388 | 1637 | 5839 | 406 | 2804 |
| logistic | tuned | pca | 0.4805 | 0.3234 | 0.6679 | 0.4358 | 0.5405 | 0.3153 | 2991 | 4485 | 1066 | 2144 |
| logistic | tuned | lda | 0.4831 | 0.3185 | 0.6324 | 0.4236 | 0.5383 | 0.3182 | 3132 | 4344 | 1180 | 2030 |
| decision_tree | tuned | pca | 0.4325 | 0.3319 | 0.8776 | 0.4816 | 0.5836 | 0.3499 | 1805 | 5671 | 393 | 2817 |

The forest found 2,726 cancellations and missed 484. Of 8,239 alerts, 5,513 were false. Its recall reached 84.9% but precision was only 33.1%. Its accuracy was below the majority rule's 70.0%. An always-positive rule would reach 0.462 F1 here. This small margin and modest ROC-AUC limit practical value. Balanced weights change the learning objective and scores are uncalibrated. Logistic baseline predicted only negatives. Reweighting increased recall at a high false-alarm cost. The two tuned trees have similar CV means relative to their fold variation. The ranking supplies no proof of superiority.

## Dimensionality reduction

| model | representation | components | f1 | f1_std | roc_auc |
|---|---|---|---|---|---|
| logistic | original | 21 | 0.4187 | 0.0080 | 0.5321 |
| logistic | pca | 14 | 0.4178 | 0.0096 | 0.5326 |
| logistic | lda | 1 | 0.4140 | 0.0080 | 0.5315 |
| decision_tree | original | 21 | 0.4606 | 0.0223 | 0.5575 |
| decision_tree | pca | 14 | 0.4627 | 0.0188 | 0.5615 |

The fixed 90% target limits discarded variance to 10% while reducing width. Full development required 14 of 21 columns for 91.89%, with 13 or 14 components per training fold. Binary LDA has one discriminant. Its ratio of 1 refers to between-class separation. PCA slightly improved tree F1 and slightly reduced logistic F1. LDA reduced logistic F1. These controlled comparisons held the original tuned settings fixed to isolate the representation change. The deployment contest was limited in advance to the three families with full inputs. See pca_variance.csv and pca_lda_cv.csv.

## Simplifications and verification

Separate model files, baseline.py, tune.py and a shared preprocessing module feed one pipeline. This pipeline replaces separate ADR-based cleaning and late-cohort logic. The fold-safe calendar transformer travels with each saved model. No unused SVM branch, file-driven candidate selection, redundant imputation, extra PCA target search or repeated fit for the original reduction comparison. Both CLI paths use the same input rules. Legacy classification outputs were retired. Team regression and clustering are preserved.

Run the README commands. The classification suite checks source labels, split reconstruction, date grouping, search summaries, malformed records, unseen categories, all nine saved evaluations, selection and fresh-process inference. 16 classification tests and 41 total repository tests passed with 14 Matplotlib dependency deprecation warnings. The test of saved scores reloads pipelines and rebuilds confusion counts and metrics. These checks validate computation only. See [the requirements audit](Audit.md) for outstanding work.

### Repeatability check after simplification

A second full training run reproduced the 42,742 development fold assignments, every search score within numerical precision, the selected parameters and the entire historical prediction CSV byte for byte (10,686 rows × nine configurations). The preliminary CLI also reports standard deviations. Execution times vary. Reproduction checks arithmetic and behavior. The prior holdout exposure still applies.
