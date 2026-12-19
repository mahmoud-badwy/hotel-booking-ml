# Classification requirements checklist

Official source: CSE382_Project_Description_Milestones (3).pdf, 13 pages. This checklist covers applicable requirements throughout the PDF. Status meanings: PASS = implemented and checked; FAIL = unmet; BLOCKED = cannot be proved or needs external material; NOT APPLICABLE = teammate task.

| PDF section | Requirement | Status | Evidence |
|---|---|---|---|
| 5 | Python and standard ML libraries | PASS | src/classification and requirements.txt |
| 5 | Modular CLI or GUI, not notebook-only | PASS | main.py and app/streamlit_app.py; GUI headless tests passed |
| 5 | Fixed seeds and reproducible preprocessing | PASS | config.yaml seed 42, saved split, five-fold CV, pipeline.py |
| 5 | Save preprocessing, reductions and models | PASS | artifacts/classification/best_pipeline.joblib and nine all_models joblibs |
| 5 | Inference loads saved artifact | PASS | predict_cancellation; saved-pipeline parity test |
| 6 | Dimensions, types, missingness, duplicates, unusual values, ranges | PASS | rework/classification_data_checks.txt; 79,330 x 31, full 31-column check |
| 6 | EDA plots and statistics | PASS | target, lead-time and four cancellation-rate plots in rework/ |
| 6 | Skew and outliers | PASS | skew, quartiles, max and negative counts in classification_data_checks.txt |
| 6 | Justified missing handling and encoding | PASS | median and constant imputation, one-hot in classification_preprocessing.py |
| 6 | Scale where needed | PASS | StandardScaler inside all pipelines |
| 6 | Justified reproducible feature engineering | PASS | No engineered features; P1 source fields only |
| 6 | Train/test plus validation strategy | PASS | shared seed-42 80/20 saved split and five stratified CV folds |
| 6 | Consistent pipelines | PASS | prep, optional reduction, model inside one sklearn Pipeline |
| 6 | Direct and indirect leakage audit | PASS | feature_audit.csv, excluded_feature_evidence.csv, report section |
| 6, 8, 16 | Prove mutable recorded P1 fields equal original booking-entry values | BLOCKED | Original paper uses a day-before-arrival snapshot; no original PMS history in H2 |
| 8 | Predict all IsCanceled outcomes at stated booking-entry point | PASS | H2 IsCanceled target, no late-cancellation filter |
| 8 | Three different baseline and tuned classifiers | PASS | Nine same-protocol rows in final_results.csv; LR rows are reference runs because teammate LR protocol differs |
| 8 | Accuracy, precision, recall, F1, confusion matrix | PASS | final_results.csv and nine confusion_matrix_*.png |
| 8 | ROC-AUC and/or PR-AUC | PASS | Both ROC-AUC and average precision in final_results.csv |
| 8 | CV results and final holdout results | PASS | comparison_cv.csv and final_results.csv |
| 8 | Independent fresh final test | BLOCKED | The shared holdout was inspected in earlier work; this run uses it only after CV selection |
| 9 | PCA on prepared numerical matrix, variance and component choice | PASS | pca_variance.png, pca_variance_components.csv, final_results.csv |
| 9 | Two classifiers original versus PCA | PASS | lr_original_pca_lda.csv and dt_original_vs_pca.csv |
| 9 | LDA and original/PCA/LDA classifier comparison | PASS | LR_LDA one component and lr_original_pca_lda.csv |
| 9 | Fitted reductions inside pipeline/folds | PASS | pipeline.py and GridSearchCV; pipeline order test |
| 11 | Tune every selected classifier | PASS | 10 LR, 30 DT, 15 RF candidates; six tuning CSVs |
| 11 | Include ensemble | PASS | Random Forest |
| 11 | Search spaces, metric and best settings | PASS | search_spaces.json (F1), best_params.json |
| 11 | No test tuning | PASS | train.py selects by development CV before loading test rows |
| 12 | Same comparison protocol | PASS | P1 reference LR and user DT/RF use the same rows, folds, scoring and threshold; teammate saved LR numbers are excluded |
| 12 | Preprocessing, representation, hyperparameters, CV, test and time | PASS | final_results.csv |
| 12 | Baseline versus tuned each family | PASS | baseline_vs_tuned.csv |
| 12 | Clear deployed selection and all models | PASS | selection.txt and final_results.csv |
| 13 | View dataset, models, tuning and classification inference in app | PASS | existing Streamlit GUI and headless tests |
| 13 | Regression and clustering sections still load | PASS | GUI headless test and two focused teammate tests |
| 13 | Regression and clustering saved-artifact live inference | BLOCKED | Their fitted artifacts were absent from this checkout; their code was preserved |
| 16 | Dedicated classification leakage audit and feature reasons | PASS | report section, 31-column feature audit |
| 16 | Fold-local preprocessing, PCA/LDA, tuning; final holdout separation | PASS | pipeline.py, tune.py, train.py |
| 16 | Regression and clustering audit | NOT APPLICABLE | Teammate-owned tasks; existing team docs preserved |
| 17 | Source ZIP, README, dependencies, results and report section | PASS | deliverables/Classification_Source_Rework.zip; README and outputs |
| 17 | Trained artifacts local but excluded from ZIP | PASS | artifacts/classification locally; ZIP inventory check |
| 17 | Live demonstration to examiner | BLOCKED | Requires a scheduled live discussion |
| 18 | Milestone 2 submission and submitted commit SHA | BLOCKED | Submitted SHA is not verified; later branch cannot change past submission |
| 19 | Classification 3 families baseline/tuned and PCA/LDA | PASS | final_results.csv, two reduction tables; LR reference must be replaced with teammate matched run for team ownership |
| 19 | Saved deployment inference | PASS | best_pipeline.joblib and prediction test |
| 21 | H2 only, original source labels | PASS | data/raw/H2.csv; feature audit matches all 31 source labels |
| 21 | No notebook-only, no hard-coded predictions | PASS | CLI/GUI and joblib inference |
| 21 | Individual GitHub contribution visible for this new branch | BLOCKED | Branch has local commits only; no push authorized by current prompt |

The exact historical-holdout scores are diagnostic. No result here proves production performance at booking creation.

