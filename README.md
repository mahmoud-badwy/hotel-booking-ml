# CSE382 City Hotel | Classification review

[Team repository](https://github.com/mahmoud-badwy/hotel-booking-ml) Â· default branch snapshot 3dfb6ecf0f5dd8cf1da9ee9c910526898bb5d100. This branch contains the reviewed classification changes. Submitted milestone SHA unknown. Confirm it from the actual submission before claiming this is the submitted version.

See [the classification file map](docs/Discussion.md#where-to-find-each-step). Training starts in src/classification/train.py. Fixed baseline fitting, tuning and preprocessing live in separate modules. Each grid includes its fixed baseline, so the baseline uses the matching CV scores and a separate full-development fit. The baseline settings are fixed before looking at scores.

## Reproduce in Windows PowerShell

Extract Classification_Source.zip into a new folder. Start in that folder. H2.csv and the shared split are included. Use Python 3.11, 64-bit. These pins cover classification. The team's requirements.txt covers additional tasks.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-classification.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe main.py classification --action analyze
.\.venv\Scripts\python.exe main.py classification --action train --model all --n-jobs 2
.\.venv\Scripts\python.exe main.py classification --action results
.\.venv\Scripts\python.exe main.py classification --action tuning
.\.venv\Scripts\python.exe main.py classification --action predict --booking docs/example_booking.json
.\.venv\Scripts\python.exe -m pytest tests/test_classification.py -q
~~~

For a quick demo, install the pins and extract Classification_Artifacts.zip into the same folder so artifacts/classification is beside src. Start at results. Load only trusted joblib files. Keep fitted files out of the submission. Rerun all after any interrupted training. Times vary by machine. Preserve source and data bytes when extracting. A Git clone uses .gitattributes to restore the tested H2.csv with CRLF endings and the split and model script with LF. If using GitHub Download ZIP with LF-only H2.csv, save that CSV with CRLF in your editor before training.

Enter the actual PMS entry date in YYYY-MM-DD and the integer IsRepeatedGuest flag (0 or 1) in a copy of docs/example_booking.json. Provide only those two keys. Replace the booking filename in the command. Use at entry, before a cancellation. The app cannot check PMS history. Dates outside the observed entry period are extrapolation. The balanced model's score is uncalibrated.

Results are in outputs/classification/reviewed_m2. The shared train --task classification command accepts baseline, dummy, logistic for preliminary CV and all for the complete run. Individual --action train --model logistic, random_forest or decision_tree runs are exploratory and write individual results. Only all updates deployment. The historical holdout was previously inspected. See docs/classification.md, docs/Leakage.md, docs/Audit.md and docs/Discussion.md.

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



Put the original City Hotel `H2.csv` in `data/raw/H2.csv` before running. The clustering workflow uses an independent preprocessing pipeline and compares baseline and tuned K-Means, agglomerative clustering and Gaussian mixtures.



Results, PCA and hierarchical figures, and the generated report are in `outputs/clustering/`. Fitted objects are saved in the ignored `artifacts/clustering/` folder. See [the implementation guide](docs/clustering/README.md) and [the measured report](outputs/clustering/CLUSTERING_REPORT.md). This workflow does not use cancellation or ADR as model inputs or read the supervised split.

