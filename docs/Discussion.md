# Individual discussion guide

Historical notes for an earlier narrow-feature experiment. Current P1 work is in [classification_report_section.md](classification_report_section.md).

**What do we predict?** At PMS entry, predict whether this H2 booking will eventually be canceled. Class 1 includes no-shows. A booking canceled weeks before arrival still belongs in this question.

**What changed?** The old version counted only bookings still active the evening before arrival. It missed most cancellations by design. Its inputs described later snapshots. The new version uses the entry calendar and an existing-profile flag. This trades away information to limit timing risk.

**Walk through the code**

1. main.py reads the action. analysis.py summarizes development data. In src/classification/data.py, data checks the file and split. The same seed gives reproducible random choices.
2. booking_dates subtracts LeadTime from arrival. For March 1, 2016 with a lead of one day the entry date is February 29. historical_inputs gives the same two fields entered in the demo.
3. calendar_features extracts year, month and weekday and keeps IsRepeatedGuest. Year represents trend. Month and weekday represent seasonal and weekly patterns. A flag of 1 means a matching profile already existed. Whether it was linked immediately is uncertain.
4. pipeline chains these steps. Scaling subtracts the training mean and divides by training standard deviation. One-hot encoding makes separate yes/no columns for months and weekdays. Unknown categories yield zeros. Invalid live dates or flags are rejected. No required model input was missing.
5. folds keeps each entry date together. Each of five groups takes a turn as validation. The other four teach the pipeline. No validation example teaches its scaler, encoder, PCA or LDA.
6. Logistic Regression converts a weighted sum to a score with a sigmoid. Smaller C means stronger regularization. max_iter=1000 gives the solver room to converge. A Decision Tree asks a sequence of questions. Depth limits the questions and minimum leaf size prevents tiny groups. Random Forest averages many randomized trees. More trees can stabilize results and cost more time.
7. GridSearchCV tries every listed combination. Balanced weights give rarer cancellations more influence. The baseline is a fixed starting setting, even when it also appears in the grid. Each winner is refitted on all development data.
8. PCA compresses the encoded inputs using variation alone. LDA uses labels to separate classes. Two classes allow one direction. Reductions test a separate question at fixed classifier settings.
9. evaluate loads pipelines. predict loads the selected one and returns 1 when its class-1 score exceeds 0.5. A tie goes to 0. A balanced score of 0.53 does not establish a real 53% cancellation risk.

**How do I explain the numbers?** Read the confusion matrix by actual row and predicted column. A false positive is a false alarm. A false negative misses a cancellation. Accuracy is the share correct. Precision asks how many alerts were right. Recall asks how many cancellations we caught. F1 is twice precision times recall divided by their sum. ROC-AUC measures ranking across thresholds. Average precision summarizes precision as recall increases.

**Why is the winner weak?** The forest caught about 85% but only one in three alerts was correct. Even flagging everyone would score about 0.462 F1 on this historical split. The forest's 0.476 is a small improvement. The features describe large groups of people alike. There is no evidence of reliable performance on future customers.

**What remains uncertain?** Earlier experiments saw the holdout. Repeating or reshuffling those rows cannot undo that. We need unseen later bookings, event timestamps and anonymous group IDs. During discussion explain the shared loader, ADR regression goal and unsupervised clustering goal with your teammates. Use README commands for the demo.

## Where to find each step

Start with src/classification/train.py. run_experiments calls train for each family. The following paths are relative to src/classification unless they start with src/.

| File | What to explain |
|---|---|
| data.py and analysis.py | Source checks, shared split and development statistics |
| src/features/classification_features.py | Entry date reconstruction and calendar features |
| src/preprocessing/classification_preprocessing.py | StandardScaler and OneHotEncoder |
| pipeline.py | Joins feature creation, preprocessing, optional reduction and classifier |
| models/logistic.py | Logistic regression settings |
| models/random_forest.py | Random forest settings |
| models/decision_tree.py | Decision tree settings |
| models/__init__.py | Looks up the requested model |
| baseline.py | Fits each fixed baseline and supports the preliminary CLI |
| tune.py | Search spaces and GridSearchCV with F1 selection |
| evaluate.py | Grouped folds and metric calculations |
| pca_experiment.py | PCA and LDA comparisons |
| plots.py | Variance curve and confusion matrices |
| final_eval.py | Historical scoring, majority reference and overlap checks |
| report.py | Result paths, JSON and code fingerprint |
| predict.py | Validates new bookings and loads the selected pipeline |
| final_m2.py | Preserves the old calendar_features import for earlier joblib files |

## How to explain the training flow

- The baseline pipeline already knows its settings. get_params() returns them with their full names. We look up those settings in the grid results to reuse their five scores.
- The tuned rows stay in memory. CSV files are for viewing results. clone(original) keeps the winning settings and clears learned values so each new fold starts fresh.
- original[:-1] runs the steps before the classifier to get the numeric matrix for the variance plot. The plot describes the development fit. The fold pipelines still fit their own PCA.
- Each validation row gets one fold number. The saved table pairs that number with the source row index.
- Evaluation follows the actual training results. The same pipeline turns a live booking into features once. The separate preliminary command remains for the team CLI.
