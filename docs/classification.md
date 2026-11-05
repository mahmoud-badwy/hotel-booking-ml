# Classification baseline

Run the imported cancellation baselines from the project root:

```powershell
python main.py train --task classification --model baseline --n-jobs 1
```

`--model dummy` runs only the majority-class reference; `--model logistic` runs only logistic regression. `baseline` and `all` run both. Results go to `outputs/classification/baseline_results.csv` and the logistic regression confusion plot goes to `outputs/classification/baseline_confusion_matrix.png`. The fitted logistic regression pipeline is saved under the ignored `artifacts/classification/` directory.

Classification uses the shared cleaned H2 data and the shared stratified dev/test split. It fits preprocessing within each cross-validation fold on the dev partition. The locked test partition is not used for baseline selection or evaluation. The imported cleaning rules remove zero-guest records and rows with ADR outside 0–1000 **after** the split; the row counts are saved in `outputs/classification/cleaning_report.json`.

The imported feature set includes ADR and excludes `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, and `DaysInWaitingList`. The classifier predicts `IsCanceled`. The saved pipeline accepts the engineered feature columns listed in its artifact metadata; use `load_classification_data` or the classification cleaning and engineering functions to prepare rows before prediction.
