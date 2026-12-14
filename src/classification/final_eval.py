import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate

from src.artifacts.loader import load_artifact
from src.features.classification_features import calendar_features, historical_inputs
from .evaluate import SCORING, metrics, summarize_cv
from .pipeline import pipeline
from .plots import plot_confusion
from .report import folder, write_json


def evaluate(candidates, inputs, labels, cfg):
    out = folder(cfg)
    rows = []
    predictions = pd.DataFrame({"row_index": inputs.index, "IsCanceled": labels.to_numpy()})
    for candidate in candidates:
        name = candidate["model"]
        configuration = candidate["configuration"]
        representation = candidate["representation"]
        suffix = configuration if representation == "original" else representation
        artifact = "reviewed_" + name + "_" + suffix
        fitted, _ = load_artifact("classification", artifact, cfg=cfg)
        probabilities = fitted.predict_proba(inputs)[:, 1]
        row = {"model": name, "configuration": configuration, "representation": representation,
               "evaluation": "previously inspected historical holdout", "rows": len(labels),
               **metrics(labels, probabilities)}
        rows.append(row)
        predictions[artifact] = probabilities
        if representation == "original":
            plot_confusion(row, name, configuration, out)
    pd.DataFrame(rows).to_csv(out / "comparison_historical_holdout.csv", index=False)
    predictions.to_csv(out / "historical_predictions.csv", index=False)


def final_evaluation(frame, development_indices, test_indices, inputs, labels, cv, candidates, cfg, jobs):
    out = folder(cfg)
    reference = pipeline(DummyClassifier(strategy="most_frequent"))
    reference_scores = cross_validate(reference, inputs, labels, cv=cv, scoring=SCORING, n_jobs=jobs)
    reference.fit(inputs, labels)
    holdout = frame.iloc[test_indices]
    holdout_inputs = historical_inputs(holdout)
    holdout_labels = holdout["IsCanceled"]
    reference_row = summarize_cv(reference_scores)
    write_json(out / "majority_reference.json", {"cv": reference_row,
               "historical_holdout": metrics(holdout_labels, reference.predict_proba(holdout_inputs)[:, 1])})
    evaluate(candidates, holdout_inputs, holdout_labels, cfg)
    calendar = pd.util.hash_pandas_object(calendar_features(historical_inputs(frame)), index=False)
    calendar_matches = calendar.loc[test_indices].isin(calendar.loc[development_indices])
    signature_columns = [column for column in frame if column not in ["IsCanceled", "ReservationStatus", "ReservationStatusDate"]]
    signatures = pd.util.hash_pandas_object(frame[signature_columns], index=False)
    audit = {"deduplicated_rows": len(frame), "development_rows": len(inputs),
             "development_positive": int(labels.sum()), "historical_holdout_rows": len(holdout),
             "historical_holdout_positive": int(holdout_labels.sum()), "removed_development_rows": 0,
             "holdout_rows_with_training_calendar_features": int(calendar_matches.sum()),
             "holdout_rows_with_identical_nonoutcome_snapshot": int(signatures.iloc[test_indices].isin(signatures.iloc[development_indices]).sum()),
             "related_booking_separation": "not established: customer/group identifiers absent",
             "independent_final_test": "BLOCKED: historical holdout was already inspected"}
    write_json(out / "data_audit.json", audit)
