# CSE382 — City Hotel (H2) End-to-End Machine Learning Project

- **GitHub Repository:** https://github.com/mahmoud-badwy/hotel-booking-ml
- **Branching Guide:** See [BRANCHING.md](BRANCHING.md)
- **Classification branch:** `classification-rework`; the exact commit SHA is included in the source ZIP README after packaging.

## 1. Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Launch End-to-End Streamlit GUI

Ensure saved artifacts exist locally in `artifacts/` (excluded from ZIP per project rules; regenerate using the task commands below), then launch:

```powershell
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

## 3. Task A — Regression (`ADR`)

Modular implementation in `src/regression/` (`data.py`, `pipeline.py`, `train.py`, `evaluate.py`, `plots.py`) comparing 3 baseline + 3 tuned models (`ridge`, `random_forest`, `xgboost`) plus PCA (`95%` variance = 39/150 dims):

```powershell
.\.venv\Scripts\python.exe main.py train --task regression --model all
.\.venv\Scripts\python.exe main.py tune --task regression --model all
.\.venv\Scripts\python.exe main.py pca --task regression --models ridge,xgboost
.\.venv\Scripts\python.exe main.py evaluate --task regression
.\.venv\Scripts\python.exe main.py predict --task regression
```

- **Selected Model:** `xgboost` (tuned) — CV MAE `10.166`, CV $R^2$ `0.8311` | Test MAE `9.559`, Test RMSE `14.946`, Test $R^2$ `0.8582`.
- **Outputs & Docs:** `outputs/regression/`, [docs/experiments.md](docs/experiments.md), [docs/model_selection.md](docs/model_selection.md), [docs/leakage_audit.md](docs/leakage_audit.md).

## 4. Run Full Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Task B - Classification (IsCanceled)

This later improvement branch predicts all City Hotel cancellations at booking entry. The user owns Decision Tree, Random Forest, DT PCA, feature selection, preprocessing, comparison, evaluation, saved inference, and GUI integration. Logistic Regression is the teammate's part; the LR rows here are same-protocol reference runs, not the user's work. The teammate's saved LR protocol differs, as recorded in outputs/classification/lr_protocol_note.md. The original milestone submission is unchanged. The historical holdout was inspected before this work; its scores are diagnostic, not a new independent test. See docs/classification_report_section.md for the 31-column feature audit, experiments, results, and limitations.

GitHub repository URL: https://github.com/mahmoud-badwy/hotel-booking-ml
Earlier classification development commit SHA: 20732e83d8a98a11d10dfdf3d75771c7df51a8b3
Current classification commit SHA: see the source ZIP README and `git rev-parse classification-rework`.
Base commit before this work: d13d96033b8f6c286b3ac36c74f47750515bffb6

Install Python 3.11, create a virtual environment, and install requirements.txt. Download H2.csv from https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv into data/raw/H2.csv. Use the source labels unchanged. The team-saved deduplicated split is in data/splits/. Keep the source CSV bytes consistent with the saved split.

Run in PowerShell from the repository root:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe main.py classification --action analyze
    .\.venv\Scripts\python.exe main.py train --task classification --model all
    .\.venv\Scripts\python.exe main.py tune --task classification
    .\.venv\Scripts\python.exe main.py evaluate --task classification
    .\.venv\Scripts\python.exe main.py classification --action predict --booking docs/example_request.json
    .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
    .\.venv\Scripts\python.exe -m pytest tests/test_classification.py tests/test_classification_gui.py -q

Training performs all nine configurations, P1/P2/P3 development sensitivity, and one historical holdout evaluation for each P1 configuration. The commands for tune and evaluate display saved results; they do not rerun experiments. Artifacts remain in artifacts/classification/ locally and are omitted from the source ZIP. All new tables and plots are in outputs/classification/rework/. This is the current classification output; outputs/classification/reviewed_m2/ and older top-level classification files are historical. The deployed P1 model requires the 18 fields in docs/example_request.json. Run the GUI after training; it loads the saved model.

Overfitting control: `outputs/classification/overfitting_report.csv` records training F1 and ROC-AUC, development CV scores, and their gaps for all nine configurations. Baselines keep library defaults. Tuned searches use the same five seed-42 folds and choose the smallest training-to-CV F1 gap among settings within one fold standard deviation of the highest CV F1, preferring candidates with both F1 and ROC-AUC gaps at most 0.05. The final model is the chosen configuration with the highest development CV F1. `python -m src.classification.overfitting` generates DT and RF validation and learning curves in `outputs/classification/`. The historical holdout was previously inspected and cannot independently prove future performance.

With the selected RF held fixed, removing arrival day, week, or month gave development CV F1 of 0.5897, 0.5910, and 0.5912 respectively, versus 0.5909 with all three. These differences are small. P1 remains unchanged so all nine configurations use the same 18 inputs and the GUI contract stays fixed.

## Existing team instructions


# CSE382-Hotel-Booking-ML



See [BRANCHING.md](BRANCHING.md) for the team's model branch naming convention.



## Clustering



The complete clustering workflow runs without a notebook:



```powershell

python -m pip install -r requirements.txt

python main.py train --task clustering --model all --n-jobs 1
python -m unittest discover -s tests -p test_clustering.py -v

```



Put the original City Hotel `H2.csv` in `data/raw/H2.csv` before running. The clustering workflow uses an independent preprocessing pipeline and compares baseline and tuned K-Means, agglomerative clustering, Gaussian mixtures, and DBSCAN.



Results, PCA and hierarchical figures, and the generated report are in `outputs/clustering/`. Fitted objects are saved in the ignored `artifacts/clustering/` folder. See [the implementation guide](docs/clustering/README.md) and [the measured report](outputs/clustering/CLUSTERING_REPORT.md). This workflow does not use cancellation or ADR as model inputs or read the supervised split.




