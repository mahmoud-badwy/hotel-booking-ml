from datetime import date
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.artifacts.loader import load_artifact
from src.artifacts.saver import save_artifact
from src.data.loader import load_clean_data
from src.data.split import get_splits
from src.utils.config import load_config, resolve

MODEL_NAMES = ["logistic", "random_forest", "decision_tree"]
INPUT_COLUMNS = ["BookingDate", "IsRepeatedGuest"]
NUMERIC_COLUMNS = ["BookingYear", "IsRepeatedGuest"]
CATEGORICAL_COLUMNS = ["BookingMonth", "BookingDayOfWeek"]
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}


def folder(cfg):
    path = resolve(cfg["paths"]["outputs_dir"]) / "classification" / "reviewed_m2"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def booking_dates(frame):
    arrival = pd.to_datetime(
        frame["ArrivalDateYear"].astype(str) + "-" + frame["ArrivalDateMonth"] + "-"
        + frame["ArrivalDateDayOfMonth"].astype(str), format="%Y-%B-%d", errors="raise"
    )
    lead_time = pd.to_numeric(frame["LeadTime"], errors="raise")
    if lead_time.isna().any() or (lead_time < 0).any() or (lead_time % 1 != 0).any():
        raise ValueError("LeadTime must contain nonnegative integer days")
    return arrival - pd.to_timedelta(lead_time, unit="D")


def historical_inputs(frame):
    return pd.DataFrame({"BookingDate": booking_dates(frame).dt.strftime("%Y-%m-%d"),
                         "IsRepeatedGuest": frame["IsRepeatedGuest"]}, index=frame.index)


def calendar_features(frame):
    if list(frame.columns) != INPUT_COLUMNS:
        raise ValueError("Expected BookingDate and IsRepeatedGuest, in that order")
    dates = pd.to_datetime(frame["BookingDate"], format="%Y-%m-%d", errors="raise")
    repeated = pd.to_numeric(frame["IsRepeatedGuest"], errors="raise")
    if dates.isna().any() or not repeated.isin([0, 1]).all():
        raise ValueError("BookingDate is required and IsRepeatedGuest must be 0 or 1")
    return pd.DataFrame({"BookingYear": dates.dt.year, "IsRepeatedGuest": repeated,
                         "BookingMonth": dates.dt.month.astype(str),
                         "BookingDayOfWeek": dates.dt.dayofweek.astype(str)}, index=frame.index)


def pipeline(model, reducer="passthrough"):
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLUMNS),
    ])
    return Pipeline([("features", FunctionTransformer(calendar_features)),
                     ("preprocessor", preprocessor), ("reduction", reducer), ("model", model)])


def models(seed):
    return {"logistic": LogisticRegression(max_iter=1000, random_state=seed),
            "random_forest": RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=1),
            "decision_tree": DecisionTreeClassifier(random_state=seed)}


def grids():
    return {
        "logistic": {"model__C": [0.1, 1, 10], "model__class_weight": [None, "balanced"]},
        "random_forest": {"model__n_estimators": [50, 100], "model__max_depth": [None, 8],
                          "model__class_weight": [None, "balanced"]},
        "decision_tree": {"model__max_depth": [None, 4, 8], "model__min_samples_leaf": [1, 10],
                          "model__class_weight": [None, "balanced"]},
    }


def data(cfg):
    if file_hash(resolve(cfg["paths"]["raw_data"])) != "6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4":
        raise ValueError("Use the exact supplied H2.csv for the positional split")
    frame = load_clean_data(cfg)
    if frame.shape != (53428, 31) or not frame["IsCanceled"].isin([0, 1]).all():
        raise ValueError("Expected the supplied deduplicated H2 data: 53,428 rows and 31 columns")
    development_indices, test_indices = get_splits(cfg, frame)
    split_path = resolve(cfg["paths"]["splits_dir"]) / "split_seed42_test20_dedup1.json"
    if file_hash(split_path) != "ce992848ae1adda1b4c23a2cc396d61113a3f7eefbff60fdb8192a4809db3b89":
        raise ValueError("Shared split has changed")
    combined = np.r_[development_indices, test_indices]
    if not np.array_equal(np.sort(combined), np.arange(len(frame))):
        raise ValueError("Shared split must cover each deduplicated H2 row exactly once")
    return frame, development_indices, test_indices


def folds(inputs, labels, cfg):
    splitter = StratifiedGroupKFold(n_splits=cfg["cv"]["n_splits"], shuffle=True,
                                    random_state=cfg["project"]["seed"])
    return list(splitter.split(inputs, labels, groups=inputs["BookingDate"]))


def cv_row(name, configuration, results, index, fit_seconds):
    row = {"model": name, "configuration": configuration, "representation": "original",
           "parameters": json.dumps(results["params"][index]), "fit_seconds": fit_seconds,
           "cv_fit_seconds": float(results["mean_fit_time"][index]),
           "cv_fit_seconds_std": float(results["std_fit_time"][index])}
    for metric in SCORING:
        row[metric] = float(results["mean_test_" + metric][index])
        row[metric + "_std"] = float(results["std_test_" + metric][index])
    return row


def train(name, inputs, labels, cv, cfg, jobs, partial=False):
    out = folder(cfg)
    if partial:
        out = out / "individual"
        out.mkdir(exist_ok=True)
    baseline = pipeline(models(cfg["project"]["seed"])[name])
    grid = grids()[name]
    search = GridSearchCV(baseline, grid, scoring=SCORING, refit="f1",
                          cv=cv, n_jobs=jobs, error_score="raise", return_train_score=False)
    start = time.perf_counter()
    search.fit(inputs, labels)
    elapsed = time.perf_counter() - start
    results = search.cv_results_
    pd.DataFrame(results).to_csv(out / (name + "_search.csv"), index=False)
    defaults = baseline.get_params()
    baseline_params = {key: defaults[key] for key in grid}
    baseline_index = results["params"].index(baseline_params)
    start = time.perf_counter()
    baseline.fit(inputs, labels)
    baseline_seconds = time.perf_counter() - start
    rows = []
    for configuration, fitted, index, seconds in [
        ("baseline", baseline, baseline_index, baseline_seconds),
        ("tuned", search.best_estimator_, search.best_index_, search.refit_time_),
    ]:
        row = cv_row(name, configuration, results, index, seconds)
        row["search_seconds"] = elapsed
        rows.append(row)
        prefix = "individual_" if partial else "reviewed_"
        save_artifact(fitted, "classification", prefix + name + "_" + configuration,
                      metadata={"input_columns": INPUT_COLUMNS, "parameters": results["params"][index]}, cfg=cfg)
    pd.DataFrame(rows).to_csv(out / (name + "_cv.csv"), index=False)
    print(name, search.best_params_, "CV F1", search.best_score_, flush=True)
    return rows


def save_variance(original, inputs, out):
    encoded = original[:-1].transform(inputs)
    variance = PCA(svd_solver="full").fit(encoded).explained_variance_ratio_
    variance_table = pd.DataFrame({"component": np.arange(1, len(variance) + 1),
                               "explained_variance": variance,
                               "cumulative_variance": np.cumsum(variance)})
    variance_table.to_csv(out / "pca_variance.csv", index=False)
    plt.plot(variance_table.component, variance_table.cumulative_variance)
    plt.axhline(0.9, color="red", linestyle="--")
    plt.xlabel("Components")
    plt.ylabel("Cumulative development variance")
    plt.tight_layout()
    plt.savefig(out / "pca_variance.png", dpi=140)
    plt.close()


def summarize_cv(scores):
    summary = {}
    for metric in SCORING:
        values = scores["test_" + metric]
        summary[metric] = values.mean()
        summary[metric + "_std"] = values.std()
    return summary


def reductions(tuned, inputs, labels, cv, cfg, jobs):
    out = folder(cfg)
    rows = []
    for name in ["logistic", "decision_tree"]:
        original, _ = load_artifact("classification", "reviewed_" + name + "_tuned", cfg=cfg)
        row = tuned[name].copy()
        row["components"] = len(original["preprocessor"].get_feature_names_out())
        rows.append(row)

        options = {"pca": PCA(n_components=0.9, svd_solver="full")}
        if name == "logistic":
            save_variance(original, inputs, out)
            options["lda"] = LinearDiscriminantAnalysis(n_components=1)

        for method, reducer in options.items():
            fitted = clone(original).set_params(reduction=reducer)
            scores = cross_validate(fitted, inputs, labels, cv=cv, scoring=SCORING,
                                    n_jobs=jobs, error_score="raise", return_estimator=True)
            start = time.perf_counter()
            fitted.fit(inputs, labels)
            seconds = time.perf_counter() - start
            ratios = fitted["reduction"].explained_variance_ratio_
            counts = [len(model["reduction"].explained_variance_ratio_) for model in scores["estimator"]]
            rows.append({
                "model": name, "configuration": "tuned", "representation": method,
                "parameters": row["parameters"], "fit_seconds": seconds,
                "cv_fit_seconds": scores["fit_time"].mean(),
                "components": len(ratios), "fold_components": json.dumps(counts),
                "explained_variance_ratio_sum": ratios.sum(), **summarize_cv(scores)
            })
            save_artifact(fitted, "classification", "reviewed_" + name + "_" + method, cfg=cfg)
    pd.DataFrame(rows).to_csv(out / "pca_lda_cv.csv", index=False)
    return rows


def metrics(labels, probabilities):
    predictions = (np.asarray(probabilities) > 0.5).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {"accuracy": accuracy_score(labels, predictions),
            "precision": precision_score(labels, predictions, zero_division=0),
            "recall": recall_score(labels, predictions, zero_division=0),
            "f1": f1_score(labels, predictions, zero_division=0),
            "roc_auc": roc_auc_score(labels, probabilities),
            "average_precision": average_precision_score(labels, probabilities),
            "tn": int(matrix[0, 0]), "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]), "tp": int(matrix[1, 1])}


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
            matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
            ConfusionMatrixDisplay(matrix, display_labels=["Not canceled", "Canceled"]).plot(cmap="Blues")
            plt.title(name + " " + configuration + " - historical holdout")
            plt.tight_layout()
            plt.savefig(out / (name + "_" + configuration + "_confusion.png"), dpi=140)
            plt.close()
    pd.DataFrame(rows).to_csv(out / "comparison_historical_holdout.csv", index=False)
    predictions.to_csv(out / "historical_predictions.csv", index=False)


def run(name="all", jobs=1):
    if name not in MODEL_NAMES + ["all"]:
        raise ValueError("Use all, logistic, random_forest, or decision_tree")
    cfg = load_config()
    frame, development_indices, test_indices = data(cfg)
    development = frame.iloc[development_indices]
    inputs = historical_inputs(development)
    labels = development["IsCanceled"]
    cv = folds(inputs, labels, cfg)
    out = folder(cfg)
    if name != "all":
        return train(name, inputs, labels, cv, cfg, jobs, partial=True)
    (out / "run_complete.json").unlink(missing_ok=True)
    protocol = {"target": "IsCanceled for all H2 bookings after exact duplicate removal",
                "prediction_point": "booking creation", "inputs": INPUT_COLUMNS,
                "derived_features": NUMERIC_COLUMNS + CATEGORICAL_COLUMNS,
                "booking_date": "arrival date minus LeadTime; assumes article definition holds per row",
                "development_rows": len(development), "development_positive": int(labels.sum()),
                "split": "unchanged supplied shared 80/20 split", "cv": f"{len(cv)}-fold stratified by class, grouped by entry date",
                "seed": cfg["project"]["seed"], "search_spaces": grids(), "selection": "largest tuned original-feature mean CV F1; stable model order breaks ties",
                "threshold": 0.5, "pca": "90% development-fold variance, fixed before scores",
                "reduction_selection": "exploratory only; original-feature candidates eligible for deployment",
                "test_status": "previously inspected; diagnostic only, independent final evaluation BLOCKED",
                "data_sha256": file_hash(resolve(cfg["paths"]["raw_data"])),
                "code_sha256": file_hash(__file__)}
    write_json(out / "protocol.json", protocol)
    validation_fold = np.empty(len(inputs), dtype=int)
    for fold_number, (train_indices, validation_indices) in enumerate(cv):
        if set(inputs.iloc[train_indices].BookingDate) & set(inputs.iloc[validation_indices].BookingDate):
            raise ValueError("Booking date overlaps CV folds")
        validation_fold[validation_indices] = fold_number
    fold_table = pd.DataFrame({"row_index": development_indices, "validation_fold": validation_fold})
    fold_table.to_csv(out / "cv_folds.csv", index=False)

    rows = []
    for model_name in MODEL_NAMES:
        rows.extend(train(model_name, inputs, labels, cv, cfg, jobs))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(out / "comparison_cv.csv", index=False)
    tuned = {row["model"]: row for row in rows if row["configuration"] == "tuned"}
    best = max(tuned.values(), key=lambda row: row["f1"])
    artifact = "reviewed_" + best["model"] + "_tuned"
    selected, _ = load_artifact("classification", artifact, cfg=cfg)
    selection = {"artifact": artifact, "criterion": protocol["selection"], "cv_f1": best["f1"],
                 "parameters": json.loads(best["parameters"]), "threshold": 0.5,
                 "scope": protocol["target"], "independent_test": "BLOCKED: no untouched data supplied"}
    save_artifact(selected, "classification", "reviewed_selected", metadata=selection, cfg=cfg)
    write_json(out / "selected_model.json", selection)
    experiments = reductions(tuned, inputs, labels, cv, cfg, jobs)
    reference = pipeline(DummyClassifier(strategy="most_frequent"))
    reference_scores = cross_validate(reference, inputs, labels, cv=cv, scoring=SCORING, n_jobs=jobs)
    reference.fit(inputs, labels)
    holdout = frame.iloc[test_indices]
    holdout_inputs = historical_inputs(holdout)
    holdout_labels = holdout["IsCanceled"]
    reference_row = summarize_cv(reference_scores)
    write_json(out / "majority_reference.json", {"cv": reference_row,
               "historical_holdout": metrics(holdout_labels, reference.predict_proba(holdout_inputs)[:, 1])})
    reduced = [row for row in experiments if row["representation"] != "original"]
    evaluate(rows + reduced, holdout_inputs, holdout_labels, cfg)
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
    write_json(out / "run_complete.json", {"protocol_sha256": file_hash(out / "protocol.json"),
                                          "selected_artifact": artifact, "code_sha256": file_hash(__file__)})
    print(json.dumps(selection, indent=2), flush=True)
    return comparison


def predict(booking, cfg=None):
    cfg = cfg or load_config()
    if not isinstance(booking, dict) or set(booking) != set(INPUT_COLUMNS):
        raise ValueError("Provide exactly BookingDate (YYYY-MM-DD) and IsRepeatedGuest (0 or 1)")
    if not isinstance(booking["BookingDate"], str):
        raise ValueError("BookingDate must use YYYY-MM-DD")
    if type(booking["IsRepeatedGuest"]) is not int or booking["IsRepeatedGuest"] not in [0, 1]:
        raise ValueError("IsRepeatedGuest must be integer 0 or 1")
    if date.fromisoformat(booking["BookingDate"]).isoformat() != booking["BookingDate"]:
        raise ValueError("Expected YYYY-MM-DD")
    inputs = pd.DataFrame([booking], columns=INPUT_COLUMNS)
    fitted, metadata = load_artifact("classification", "reviewed_selected", cfg=cfg)
    probability = float(fitted.predict_proba(inputs)[0, 1])
    return {"IsCanceled": int(probability > 0.5), "cancellation_probability": probability,
            "model": metadata["artifact"], "cv_f1": metadata["cv_f1"],
            "independent_test": metadata["independent_test"]}
