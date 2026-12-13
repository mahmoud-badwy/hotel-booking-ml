# Classification requirement inventory

**Classification review, 13 December 2026** · 86 PASS / 14 NOT APPLICABLE / 19 BLOCKED / 2 FAIL

The original PDF is included as materials/project_description.pdf. Its SHA-256 matches the supplied 13-page brief. The selected task includes early cancellations, arrival-day cancellations and no-shows. All 16,049 positive distinct records are retained.

Source reviewed in full: `CSE382_Project_Description_Milestones.pdf`, 13 pages. Page 13 contains only the running heading and blank space. Pages below are the physical PDF pages, not section numbers. This is an independent inventory of the original PDF, not a claim that historical output files prove correctness.

PASS means locally demonstrated for classification. FAIL means a known unmet condition. BLOCKED means evidence or a team action is still needed. NOT APPLICABLE covers other owners and optional alternatives. Paths are relative to outputs/classification/reviewed_m2, src/classification or docs. All performance evidence is retrospective.

## Unique requirements and acceptance evidence

| ID | PDF page; section | Requirement | Scope | Status | Evidence | Remaining action |
|---|---|---|---|---|---|---|
| D01 | 1; overview, 2; §2–3 | Use City Hotel H2 only; verify 79,330 rows and 31 source variables; do not combine H1 and H2. | Classification/shared | PASS | eda/summary.json lists 79,330 × 31 and exact names. test_source_and_split checks dates and labels. Leakage.md cites Table 1. | None for this check. |
| D02 | 2; §2 | Verify arrivals July 1, 2015 through August 31, 2017. | Classification/shared | PASS | eda/summary.json lists 79,330 × 31 and exact names. test_source_and_split checks dates and labels. Leakage.md cites Table 1. | None for this check. |
| D03 | 2–3; §4 | Use exact original source labels; document a one-to-one mapping if renamed. | Classification/shared | PASS | eda/summary.json lists 79,330 × 31 and exact names. test_source_and_split checks dates and labels. Leakage.md cites Table 1. | None for this check. |
| D04 | 2; §1–2 | Treat the publication as authoritative for variable meanings; recognize mixed raw/engineered PMS data. | Classification/shared | PASS | eda/summary.json lists 79,330 × 31 and exact names. test_source_and_split checks dates and labels. Leakage.md cites Table 1. | None for this check. |
| G01 | 3; §5 | Use Python for ML. | Classification | PASS | main.py and final_m2.py use Python pipelines and seed 42. README commands and test_inference_without_fit verify saved inference. | None for this check. |
| G02 | 3; §5 | Standard ML package implementations are allowed; from-scratch algorithms are not required. | Permission | NOT APPLICABLE | LR, RF, DT, PCA, LDA library implementations satisfy permitted approach. | No extra algorithm implementation required. |
| G03 | 1; overview, 3; §5 | Main solution must be a runnable modular application, not notebook-only. | Classification/shared | PASS | main.py and final_m2.py use Python pipelines and seed 42. README commands and test_inference_without_fit verify saved inference. | None for this check. |
| G04 | 3; §5 | Reproduce important preprocessing/modeling steps. | Classification | PASS | main.py and final_m2.py use Python pipelines and seed 42. README commands and test_inference_without_fit verify saved inference. | None for this check. |
| G05 | 3; §5 | Fix applicable random seeds. | Classification | PASS | main.py and final_m2.py use Python pipelines and seed 42. README commands and test_inference_without_fit verify saved inference. | None for this check. |
| G06 | 3; §5 | Save trained preprocessing, encoders, reducers and final models as reusable artifacts. | Classification | PASS | Ten joblib pipelines with metadata in Classification_Artifacts.zip. Nine comparisons plus deployment copy. | None for this check. |
| G07 | 3; §5 | Inference loads artifacts without retraining on startup. | Classification | PASS | main.py and final_m2.py use Python pipelines and seed 42. README commands and test_inference_without_fit verify saved inference. | None for this check. |
| E01 | 4; §6 bullet 1 | Inspect dimensions. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E02 | 4; §6 bullet 1 | Inspect variable types. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E03 | 4; §6 bullet 1 | Inspect duplicates. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E04 | 4; §6 bullet 1 | Inspect missing values. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E05 | 4; §6 bullet 1 | Inspect invalid or unusual values. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E06 | 4; §6 bullet 1 | Inspect categorical cardinality. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E07 | 4; §6 bullet 1 | Inspect data ranges. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E08 | 4; §6 bullet 2 | Produce suitable exploratory plots. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E09 | 4; §6 bullet 2 | Produce summary statistics. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E10 | 4; §6 bullet 3 | Investigate skewed variables. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E11 | 4; §6 bullet 3 | Investigate outliers. | Classification/shared | PASS | analysis.py, eda/summary.csv, category_counts.csv, summary.json and three EDA plots. See report Population and preparation. | None for this check. |
| E12 | 4; §6 bullet 4 | Justify missing-value handling. | Classification | PASS | Report preparation. Complete inputs, reject invalid bookings. Unused nullable columns excluded. | None for this check. |
| E13 | 4; §6 bullet 5 | Encode categories appropriately. | Classification | PASS | pipeline uses OneHotEncoder. test_unknown_calendar_category passed. | None for this check. |
| E14 | 4; §6 bullet 6 | Scale/normalize where needed. | Classification | PASS | pipeline uses StandardScaler fitted within each fold on year and repeat flag. | None for this check. |
| E15 | 4; §6 bullet 7 | Engineer only justified reproducible features. | Classification | PASS | booking_dates and calendar_features. Leap day and zero lead tested. See C03. | None for this check. |
| E16 | 4; §6 bullet 8 | Define train/validation/test or train/test plus CV strategy. | Classification | PASS | test_source_and_split reconstructed saved split and all date-grouped validation memberships. | None for this check. |
| E17 | 4; §6 bullet 9 | Apply preprocessing consistently through pipelines/equivalent. | Classification | PASS | pipeline and test_all_saved_scores verified encoder, scaler and reducers on reload. | None for this check. |
| E18 | 4; §6 bullet 10 | Audit complete direct/indirect leakage. | Classification | PASS | Leakage.md covers all 31 fields, earlier filters and overlap. Residual uncertainty C08. | None for this check. |
| C01 | 5; §8 | Predict binary IsCanceled: whether a booking will eventually be canceled. | Classification | PASS | Report population and six comparison_cv.csv rows. test_search_and_selection checks each family and fixed baseline. | None for this check. |
| C02 | 5; §8 | Define reasonable booking-lifecycle prediction point. | Classification | PASS | Report population and six comparison_cv.csv rows. test_search_and_selection checks each family and fixed baseline. | None for this check. |
| C03 | 5–6; §8 | Features must match the stated prediction point. | Classification | BLOCKED | Booking entry is defined. Historical reconstruction and profile association timing are assumptions. | Verify original PMS timestamps and profile linkage. |
| C04 | 5; §8 | Evaluate at least three different classification models. | Classification | PASS | Report population and six comparison_cv.csv rows. test_search_and_selection checks each family and fixed baseline. | None for this check. |
| C05 | 5; §8 | Evaluate each model in untuned/baseline form. | Classification | PASS | Report population and six comparison_cv.csv rows. test_search_and_selection checks each family and fixed baseline. | None for this check. |
| C06 | 5; §8 | Evaluate each model in tuned form. | Classification | PASS | Report population and six comparison_cv.csv rows. test_search_and_selection checks each family and fixed baseline. | None for this check. |
| C07 | 5; §8 candidates | If selecting SVM, include at least one kernel-based experiment. | Conditional | NOT APPLICABLE | SVM is one candidate in a list, not a mandatory fourth family. LR/RF/DT are valid choices. | Unused SVM path removed. |
| M01 | 5; §8 metrics | Report accuracy. | Classification | PASS | comparison_cv.csv and comparison_historical_holdout.csv. test_all_saved_scores recomputed nine rows including TN/FP/FN/TP and ROC-AUC. | None for this check. |
| M02 | 5; §8 metrics | Report precision. | Classification | PASS | comparison_cv.csv and comparison_historical_holdout.csv. test_all_saved_scores recomputed nine rows including TN/FP/FN/TP and ROC-AUC. | None for this check. |
| M03 | 6; §8 metrics | Report recall. | Classification | PASS | comparison_cv.csv and comparison_historical_holdout.csv. test_all_saved_scores recomputed nine rows including TN/FP/FN/TP and ROC-AUC. | None for this check. |
| M04 | 6; §8 metrics | Report F1. | Classification | PASS | comparison_cv.csv and comparison_historical_holdout.csv. test_all_saved_scores recomputed nine rows including TN/FP/FN/TP and ROC-AUC. | None for this check. |
| M05 | 6; §8 metrics | Report confusion matrix. | Classification | PASS | comparison_cv.csv and comparison_historical_holdout.csv. test_all_saved_scores recomputed nine rows including TN/FP/FN/TP and ROC-AUC. | None for this check. |
| M06 | 6; §8 metrics | Report ROC-AUC and/or PR-AUC where appropriate. | Classification | PASS | comparison_cv.csv and comparison_historical_holdout.csv. test_all_saved_scores recomputed nine rows including TN/FP/FN/TP and ROC-AUC. | None for this check. |
| M07 | 6; §8 metrics | Report cross-validation results. | Classification | PASS | comparison_cv.csv and comparison_historical_holdout.csv. test_all_saved_scores recomputed nine rows including TN/FP/FN/TP and ROC-AUC. | None for this check. |
| M08 | 6; §8 metrics | Report final test-set performance. | Classification | BLOCKED | Historical results computed and replayed, but earlier work inspected the split. | Freeze the model and score genuinely untouched records once. |
| C08 | 6; §8 final paragraph | Avoid direct and indirect leakage; inspect semantic timing of every candidate feature. | Classification | BLOCKED | All 31 fields reviewed. 103 matching nonoutcome snapshots, missing customer IDs and uncertain timing. | Obtain timestamped data with anonymous guest and group IDs. |
| R01 | 6; §9 bullet 1 | Apply PCA to appropriately prepared numerical features. | Classification | PASS | reductions(), pca_variance.csv and pca_lda_cv.csv. Report explains 90%, 14/21 columns and one binary discriminant. Saved reducers replayed. | None for this check. |
| R02 | 6; §9 bullet 2 | Report explained variance. | Classification | PASS | reductions(), pca_variance.csv and pca_lda_cv.csv. Report explains 90%, 14/21 columns and one binary discriminant. Saved reducers replayed. | None for this check. |
| R03 | 6; §9 bullet 2 | Justify retained PCA component number. | Classification | PASS | reductions(), pca_variance.csv and pca_lda_cv.csv. Report explains 90%, 14/21 columns and one binary discriminant. Saved reducers replayed. | None for this check. |
| R04 | 6; §9 bullet 3 | Compare at least two supervised models with and without PCA. | Classification | PASS | reductions(), pca_variance.csv and pca_lda_cv.csv. Report explains 90%, 14/21 columns and one binary discriminant. Saved reducers replayed. | None for this check. |
| R05 | 6; §9 bullet 4 | Apply LDA to classification where appropriate. | Classification | PASS | reductions(), pca_variance.csv and pca_lda_cv.csv. Report explains 90%, 14/21 columns and one binary discriminant. Saved reducers replayed. | None for this check. |
| R06 | 6; §9 bullet 5 | Compare original, PCA and LDA for at least one classifier. | Classification | PASS | reductions(), pca_variance.csv and pca_lda_cv.csv. Report explains 90%, 14/21 columns and one binary discriminant. Saved reducers replayed. | None for this check. |
| R07 | 6; §9 bullet 6 | Integrate fitted transformations correctly in modeling pipeline. | Classification | PASS | reductions(), pca_variance.csv and pca_lda_cv.csv. Report explains 90%, 14/21 columns and one binary discriminant. Saved reducers replayed. | None for this check. |
| H01 | 7; §11 paragraph | Hyperparameter optimization is mandatory using an allowed optimizer. | Classification | PASS | protocol.json, three search CSVs and comparison_cv.csv. test_search_and_selection checks 26 grid rows across five folds and winner. | None for this check. |
| H02 | 7; §11 classification bullet | Tune all selected classification models, at least three. | Classification | PASS | protocol.json, three search CSVs and comparison_cv.csv. test_search_and_selection checks 26 grid rows across five folds and winner. | None for this check. |
| H03 | 7; §11 ensemble bullet | Include at least one supervised ensemble/boosting model. | Classification/shared | PASS | RandomForestClassifier, 50 and 100 trees. See random_forest_search.csv. | None for this check. |
| H04 | 7; §11 search bullet | Document search spaces. | Classification | PASS | protocol.json, three search CSVs and comparison_cv.csv. test_search_and_selection checks 26 grid rows across five folds and winner. | None for this check. |
| H05 | 7; §11 search bullet | Document optimization metric. | Classification | PASS | protocol.json, three search CSVs and comparison_cv.csv. test_search_and_selection checks 26 grid rows across five folds and winner. | None for this check. |
| H06 | 7; §11 test bullet | Do not use final test for repeated hyperparameter selection. | Classification | PASS | Reviewed run fixes protocol and selects by development F1 before holdout predictions. Prior exposure remains T11. | None for this check. |
| H07 | 7; §11 best bullet | Store and report best configuration. | Classification | PASS | protocol.json, three search CSVs and comparison_cv.csv. test_search_and_selection checks 26 grid rows across five folds and winner. | None for this check. |
| F01 | 7; §12 bullet 1 | Use consistent fair experimental protocol. | Classification | PASS | Report Models and selection, cv_folds.csv, comparison_cv.csv, comparison_historical_holdout.csv and selected_model.json. Historical evaluation only. | None for this check. |
| F02 | 7; §12 bullet 2 | Record preprocessing configuration. | Classification | PASS | Report Models and selection, cv_folds.csv, comparison_cv.csv, comparison_historical_holdout.csv and selected_model.json. Historical evaluation only. | None for this check. |
| F03 | 7; §12 bullet 2 | Record feature representation. | Classification | PASS | Report Models and selection, cv_folds.csv, comparison_cv.csv, comparison_historical_holdout.csv and selected_model.json. Historical evaluation only. | None for this check. |
| F04 | 7; §12 bullet 2 | Record hyperparameters. | Classification | PASS | Report Models and selection, cv_folds.csv, comparison_cv.csv, comparison_historical_holdout.csv and selected_model.json. Historical evaluation only. | None for this check. |
| F05 | 7; §12 bullet 2 | Record validation/CV and test results. | Classification | PASS | Report Models and selection, cv_folds.csv, comparison_cv.csv, comparison_historical_holdout.csv and selected_model.json. Historical evaluation only. | None for this check. |
| F06 | 7; §12 bullet 2 | Record training time. | Classification | PASS | Report Models and selection, cv_folds.csv, comparison_cv.csv, comparison_historical_holdout.csv and selected_model.json. Historical evaluation only. | None for this check. |
| F07 | 7; §12 bullet 3 | Report baseline and tuned results for every selected family. | Classification | PASS | Report Models and selection, cv_folds.csv, comparison_cv.csv, comparison_historical_holdout.csv and selected_model.json. Historical evaluation only. | None for this check. |
| F08 | 7; §12 bullet 4 | Clearly state criterion selecting deployed classifier. | Classification | PASS | Report Models and selection, cv_folds.csv, comparison_cv.csv, comparison_historical_holdout.csv and selected_model.json. Historical evaluation only. | None for this check. |
| F09 | 7; §12 bullet 5 | Compare families, not only best model. | Classification | PASS | Report Models and selection, cv_folds.csv, comparison_cv.csv, comparison_historical_holdout.csv and selected_model.json. Historical evaluation only. | None for this check. |
| A01 | 7–8; §13 | Usable without opening code/notebooks. | Classification/shared | PASS | main.py classification command. README demo, test_inference_without_fit and saved outputs verify CLI behavior. | None for this check. |
| A02 | 8; §13 bullet 1 | View basic dataset information and analysis results. | Classification/shared | PASS | Executed --action analyze. The CLI prints the dataset summary and paths to statistics and figures. | None for this check. |
| A03 | 8; §13 bullet 2 | Train models or load trained artifacts. | Classification | PASS | main.py classification command. README demo, test_inference_without_fit and saved outputs verify CLI behavior. | None for this check. |
| A04 | 8; §13 bullet 3 | View model comparison results. | Classification | PASS | main.py classification command. README demo, test_inference_without_fit and saved outputs verify CLI behavior. | None for this check. |
| A05 | 8; §13 bullet 4 | Run or inspect hyperparameter tuning results. | Classification | PASS | main.py classification command. README demo, test_inference_without_fit and saved outputs verify CLI behavior. | None for this check. |
| A06 | 8; §13 bullet 5 | Obtain ADR regression prediction. | Team/regression | NOT APPLICABLE | Outside user's task. | Preserve teammate code; full-team app verification remains external. |
| A07 | 8; §13 bullet 6 | Enter/select booking and obtain IsCanceled prediction. | Classification | PASS | main.py classification command. README demo, test_inference_without_fit and saved outputs verify CLI behavior. | None for this check. |
| A08 | 8; §13 bullet 7 | Run/view clustering analysis. | Team/clustering | NOT APPLICABLE | Outside user's task. | Preserve teammate code; full-team app verification remains external. |
| A09 | 8; §13 bullet 8 | Display selected model and relevant evaluation information. | Classification | PASS | main.py classification command. README demo, test_inference_without_fit and saved outputs verify CLI behavior. | None for this check. |
| A10 | 8; §14 | Suggested command spellings are examples only. | Permission | NOT APPLICABLE | No requirement to mimic example CLI syntax or choose XGBoost. | Equivalent documented CLI acceptable. |
| S01 | 8; §15 | Clean modular equivalent architecture allowed. | Classification/shared | PASS | Modular src, tests, docs, configs and outputs, with main.py entry point. | None for this check. |
| L01 | 9; §16 | Dedicated report Leakage Audit section. | Classification/shared | PASS | Report Leakage audit and Leakage.md document all 31 decisions, grouping, fold fits and historical evaluation. | None for this check. |
| L02 | 9; §16 bullet 1 | Identify regression leakage risks. | Team/regression | NOT APPLICABLE | Outside user's task. | Teammate must supply combined report section. |
| L03 | 9; §16 bullet 2 | Identify classification leakage risks. | Classification | PASS | Report Leakage audit and Leakage.md document all 31 decisions, grouping, fold fits and historical evaluation. | None for this check. |
| L04 | 9; §16 bullet 3 | Identify clustering leakage risks. | Team/clustering | NOT APPLICABLE | Outside user's task. | Teammate must supply combined report section. |
| L05 | 9; §16 bullet 4 | Explain each selected feature at prediction point. | Classification | PASS | Report Leakage audit and Leakage.md document all 31 decisions, grouping, fold fits and historical evaluation. | None for this check. |
| L06 | 9; §16 bullet 5 | Explain separation of preprocessing, feature engineering, reduction, tuning and final evaluation. | Classification | PASS | Report Leakage audit and Leakage.md document all 31 decisions, grouping, fold fits and historical evaluation. | None for this check. |
| P01 | 9; §17 item 1 | Deliver complete source repository ZIP. | Classification/team | BLOCKED | Current default branch plus local classification is packaged. Final combined milestone identity remains unknown. | Confirm submitted team tree, report and SHA. |
| P02 | 9; §17 item 1 | Include actual GitHub repository link in README. | Team/shared | PASS | README links verified team remote. git ls-remote resolved HEAD 3dfb6ec and reference branch c1a3be4. See T16. | None for this check. |
| P03 | 9; §17 item 2 | README environment setup and exact run commands. | Classification | PASS | README, requirements-classification.txt, docs/classification.md and reviewed_m2 tables/figures included in source archive. | None for this check. |
| P04 | 9; §17 item 3 | Dependency specification. | Classification/shared | PASS | README, requirements-classification.txt, docs/classification.md and reviewed_m2 tables/figures included in source archive. | None for this check. |
| P05 | 9; §17 item 4 | Generate artifacts and have them locally for discussion. | Classification | PASS | Classification_Artifacts.zip, ten pipelines. Saved scores and fresh CLI prediction checked. | None for this check. |
| P06 | 9; §17 item 4 | Exclude trained models/fitted pipelines from submitted source ZIP. | Classification/shared | PASS | Source ZIP member check excludes fitted models and artifacts. Separate local package verified. | None for this check. |
| P07 | 9; §17 item 5 | Evaluation tables and figures. | Classification | PASS | README, requirements-classification.txt, docs/classification.md and reviewed_m2 tables/figures included in source archive. | None for this check. |
| P08 | 9; §17 item 6 | Report preprocessing. | Classification | PASS | README, requirements-classification.txt, docs/classification.md and reviewed_m2 tables/figures included in source archive. | None for this check. |
| P09 | 9; §17 item 6 | Report model experiments and baseline-vs-tuned comparison. | Classification | PASS | README, requirements-classification.txt, docs/classification.md and reviewed_m2 tables/figures included in source archive. | None for this check. |
| P10 | 9; §17 item 6 | Report hyperparameter optimization. | Classification | PASS | README, requirements-classification.txt, docs/classification.md and reviewed_m2 tables/figures included in source archive. | None for this check. |
| P11 | 9; §17 item 6 | Report leakage audit. | Classification | PASS | docs/Leakage.md and report Leakage audit section. | None for this check. |
| P12 | 9; §17 item 6 | Report clustering interpretation. | Team/clustering | NOT APPLICABLE | Outside user's task. | Teammate action in combined report. |
| P13 | 9; §17 item 6 | Report final model selection. | Classification | PASS | selected_model.json and report explain maximum grouped CV F1 and tie order. | None for this check. |
| P14 | 9; §17 item 7 | Live demonstration of complete final system. | Team/live event | BLOCKED | Local classification demo passed. Current main.py has no team ADR prediction command. | Team must complete joint inference and demonstrate live. |
| T01 | 4; team bullets 1–2 | Register exactly 4–5 members using IDs. | Team/administrative | BLOCKED | No roster/registration evidence provided. | Team verify sheet registration. |
| T02 | 4; team bullet 3 | Optional Finding Team sheet if needed. | Conditional administration | NOT APPLICABLE | Existing team contributions supplied; no request to find team. | None. |
| T03 | 4; team bullet 4 | Cross-section/major team allowed; coordinate discussion time. | Team/administrative | BLOCKED | TA slot/member availability unknown. | Team confirm schedule. |
| T04 | 4; team bullet 5 | Maintain GitHub repository from beginning. | Team/history | BLOCKED | ZIP lacks verifiable complete online commit history. | Verify actual repository history externally. |
| T05 | 4; team bullet 6 | Every member contributes with own GitHub account. | Individual/history | BLOCKED | No identity/account/commit evidence provided. | User/team verify identifiable own-account contributions. |
| T06 | 4; team bullet 7 | Meaningful incremental commits throughout project. | Individual/history | BLOCKED | Cannot reconstruct compliant history through one final upload. | Verify existing historical evidence; do not fabricate commits. |
| T07 | 4; team bullet 8 | Individual technical understanding and participation assessed. | Individual/live event | BLOCKED | Discussion guide aids preparation but cannot establish mastery. | User prepare and explain complete workflow. |
| T08 | 9–11; §18 schedule | Milestone 1 submission due November 5, 2026; Milestone 2 due December 11, 2026. | Team/administrative | BLOCKED | Review date December 13; no submission receipt/history supplied. | Verify actual submitted version/time and any TA arrangements. |
| T09 | 9–11; §18 schedule | Final discussion December 18–24, 2026, TA-assigned slot; finish before December 25. | Team/live event | BLOCKED | Future event/slot not established. | Team confirm slot and prepare demo. |
| T10 | 10; §18 M1 bullet 1 | M1 repository setup, member/account identities, modular code, environment/run instructions. | Team/history | BLOCKED | Current code cannot prove historic milestone compliance. | Verify submitted M1 and identities. |
| T11 | 10; §18 M1 bullet 5 | Keep final supervised test untouched during preliminary experiments. | Classification/history | FAIL | Handover explicitly states original holdout was previously inspected. | Disclose; independent untouched data needed for independent final evaluation. |
| T12 | 10; §18 M1 bullet 6 | M1 progress report with completed work, preliminary results/audit, contributions, remaining plan. | Team/history | BLOCKED | Archived candidate docs are not submission proof. | Verify actual M1 progress report and submission. |
| T13 | 10; §18 M1 discussion policy | Optional M1 discussion; no mandatory scheduled discussion. | Permission | NOT APPLICABLE | Not a missing mandatory deliverable. | None. |
| T14 | 10; §18 M2 bullet 1 | Complete all specification requirements and correct M1 errors. | Classification/team | BLOCKED | Overall completion depends on every applicable row and team deliverables. | Resolve feasible items; disclose remaining blockers. |
| T15 | 10; §18 format bullet 1 | ZIP corresponds to milestone submitted repository version; include source, config, README, dependencies, report, tables/figures. | Classification/team | BLOCKED | Final package needs content validation and team submitted version identity. | Verify package; team determine actual submitted version. |
| T16 | 10; §18 format bullet 1 | README contains submitted commit SHA as well as repository URL. | Team/history | FAIL | Verified repository link present. The submitted commit SHA is unknown. | Verify exact submitted SHA; never invent. |
| T17 | 11; §18 live evaluation | Run submitted application, show predictions and analyses, explain experiments; individual GitHub/understanding assessed. | Team/live event | BLOCKED | Local tests only establish demo readiness. | Execute live at discussion and supply GitHub evidence. |
| T18 | 11; §20 | Report clarity/completeness; discuss preprocessing, model behavior/results, leakage and whole workflow. | Classification/individual | BLOCKED | Requires final current report plus user's live understanding. | Supply beginner guide and prepare user. |
| N01 | 4–5; §7 | Regression target/models/tuning/metrics/leakage. | Team/regression | NOT APPLICABLE | Explicitly outside user's responsibility. | Preserve code; teammate validates. |
| N02 | 6–7; §10 | Clustering models/optimization/internal metrics/plots/dendrogram/interpretation/leakage. | Team/clustering | NOT APPLICABLE | Explicitly outside user's responsibility. | Preserve code; teammate validates. |
| N03 | 7; §11 regression/clustering bullets | Tune three regressors and three clustering algorithms with appropriate criteria. | Team | NOT APPLICABLE | Classification work cannot establish these requirements. | Teammates validate; full-team readiness remains unverified. |
| N04 | 11; §20 weights | Discussion 40%, report 20%, technical 40%; internal technical weights. | Assessment context | NOT APPLICABLE | Grading structure creates no extra algorithm beyond specified work. | Reflect relevant topics in discussion guide. |

## Repeated requirements: complete occurrence map

Repeated statements below impose the same requirements as the unique rows. The IDs are part of the audit so that requirements outside §8 are not silently omitted. Each occurrence inherits its referenced row's final status/evidence; a mixed row is BLOCKED until all referenced applicable requirements pass.

| PDF occurrence | Requirement occurrence | Canonical IDs |
|---|---|---|
| p1 overview | End-to-end H2 system: regression, classification, clustering, reduction, comparison, tuning, saved artifacts, interface | D01, C01–C08, R01–R07, H01–H07, F01–F09, G06–G07, A01–A09, N01–N03 |
| p2 §1 workflow | Inspect/prepare, pipelines, multiple families, tuning, correct evaluation, usable final models | E01–E18, C04–C06, H01–H07, M01–M08, A01–A09 |
| p9 §17 closing paragraph | Notebooks supplemental only; not main app | G03 |
| p10 §18 M1 bullet 2 | H2, missing/duplicates/types/unusual/distributions/plots | D01–D04, E01–E11 |
| p10 §18 M1 bullet 3 | Prediction point, feature choices, leakage risks, reproducible split/CV | C02–C03, E16, E18, L03–L06; other tasks N01–N02 |
| p10 §18 M1 bullet 4 | Reusable imputation/encoding/scaling/engineering, training-only fitted preprocessing | E12–E17, L06 |
| p10 §18 M1 bullet 5 | Initial untuned classification, preliminary metrics/interpretation, untouched final test | C05, M01–M07, T11; other task baselines N01–N02 |
| p10 §18 M2 bullet 2 | Three classifiers baseline/tuned, spaces, criteria, best configurations | C04–C06, H01–H07, F07; other tasks N01–N03 |
| p10 §18 M2 bullet 3 | PCA/LDA/comparisons, justified selection, final supervised test | R01–R07, F01–F09, M08; clustering N02 |
| p10 §18 M2 bullet 4 | Runnable app, saved classification/regression inference, analysis/comparison access | G03, G06–G07, A01–A09 |
| p10 §18 M2 bullet 5 | Final report/audit/figures/dependencies/commands/repo link/contributions | P02–P04, P07–P13, T05–T06 |
| p10 §18 M2 bullet 6 | Prepare fitted models/preprocessors/reducers, verify loading/running before discussion | G06–G07, P05, R07 |
| p10 §18 format bullet 2 | Exclude serialized fitted files from ZIP; include regeneration code/config/commands; local artifacts mandatory | P03–P06, T15 |
| p11 §19 classification row | Three classification families, each baseline/tuned, leakage-aware consistent comparison | C01–C08, F01–F09 |
| p11 §19 PCA/LDA row | Original vs PCA; original/PCA/LDA for one classifier | R01–R07 |
| p11 §19 optimization row | Baseline/tuned for every selected family | H01–H07, F07; other tasks N03 |
| p11 §19 deployment row | Saved pipelines for new-sample classification/regression | G06–G07, A07; regression A06 |
| p11 §20 discussion paragraph | Understand whole workflow and justify features/preprocessing/models/results/leakage | T07, T17–T18 |
| p11 §20 report paragraph | Clarity, completeness, experimental evidence, figures/tables, leakage/comparison/reproduction | P03–P04, P07–P13, T18 |
| p11 §20 technical table | EDA/cleaning; classification; PCA/LDA; tuning/comparison; leakage; app/artifacts; quality/reproduction | E01–E18, C01–C08, R01–R07, H01–H07, F01–F09, L01–L06, G03–G07, A01–A09 |
| p12 §21 bullet 1 | Use H2 | D01 |
| p12 §21 bullet 2 | Do not merge H1/H2 | D01 |
| p12 §21 bullet 3 | Exact source labels or documented rename mapping | D03 |
| p12 §21 bullet 4 | No notebook-only submission | G03 |
| p12 §21 bullet 5 | Package ML implementations permitted/expected | G02 |
| p12 §21 bullet 6 | Three models each task, baseline vs tuned | C04–C06, F07; other tasks N01–N03 |
| p12 §21 bullet 7 | Do not assume every source column safe | C03, C08, L05 |
| p12 §21 bullet 8 | Do not repeatedly inspect test while choosing preprocessing/hyperparameters | H06, T11 |
| p12 §21 bullet 9 | Do not report only best model | F09 |
| p12 §21 bullet 10 | No hardcoded predictions; saved preprocessing/model inference | G06–G07, A07 |
| p12 §21 bullet 11 | Every team member understands whole workflow, may be asked any component | T07, T17–T18 |
| p12 §21 bullet 12 | Exactly 4–5 members | T01 |
| p12 §21 bullet 13 | Mandatory GitHub repository/history | T04, P02, T16 |
| p12 §21 bullet 14 | Identifiable meaningful individual contributions | T05–T07 |
| p12 §22 | Dataset article citation and mirror | D04 |

## Interpretation decisions

1. **SVM/kernel wording:** §8 says “Candidate models include” before the list. The kernel phrase belongs to its SVM bullet. It does not require adding SVM when three other listed families are selected. The same construction appears for SVR in §7. LR, RF and DT are sufficient families; Random Forest also satisfies §11's ensemble requirement. An approximate-kernel algorithm must not be mislabeled exact SVM if voluntarily retained.
2. **Test independence:** A rerun can verify that metrics were computed correctly and pipelines fit only their development portion. It cannot recreate an untouched test set after historical inspection. Reshuffling the same already inspected H2 records cannot clear the historic limitation. §8 final-test calculation and §18 untouched-test requirement must remain distinct.
3. **Prediction point/cohort:** §8 requires a reasonable point and matching predictors, but does not explicitly authorize any particular restricted cohort. A day-before active-booking cohort changes the population and excludes early cancellations. “Eventually canceled” must not be described as all-bookings performance unless the broader task is actually supported. Article evidence and team/TA approval questions need explicit treatment.
4. **GitHub:** No push is authorized. A local reconstructed snapshot is not proof of the actual submitted online SHA, incremental history, member roster, or individual participation. These remain externally verifiable items.
5. **Team scope:** Regression/clustering implementation requirements are NOT APPLICABLE to this contribution, while the complete team application/report/submission remains BLOCKED pending team validation. Preserving teammates' files does not prove their requirements pass.
6. **Schedule:** On the review date, December 13, 2026, the PDF's December 11 final deadline has passed. The package can be prepared for correction/discussion, but no claim about timely submission follows from this work. The assigned TA discussion slot still needs team confirmation.