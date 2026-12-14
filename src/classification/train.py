import json

import numpy as np
import pandas as pd

from src.artifacts.loader import load_artifact
from src.artifacts.saver import save_artifact
from src.features.classification_features import INPUT_COLUMNS, historical_inputs
from src.preprocessing.classification_preprocessing import NUMERIC_COLUMNS, CATEGORICAL_COLUMNS
from src.utils.config import load_config, resolve
from .data import data, file_hash
from .evaluate import cv_row, folds
from .final_eval import final_evaluation
from .models import MODEL_NAMES
from .pca_experiment import reductions
from .baseline import fit_baseline, preliminary
from .report import code_hash, folder, write_json
from .tune import GRIDS, tune


def run(model="baseline", n_jobs=1):
    if model == "all":
        return run_experiments("all", n_jobs)
    return preliminary(model, n_jobs)


def train(name, inputs, labels, cv, cfg, jobs, partial=False):
    out = folder(cfg)
    if partial:
        out = out / "individual"
        out.mkdir(exist_ok=True)
    seed = cfg["project"]["seed"]
    search, elapsed = tune(name, inputs, labels, cv, seed, jobs, out)
    results = search.cv_results_
    baseline, baseline_index, baseline_seconds = fit_baseline(name, inputs, labels, seed, results)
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
    return rows


def run_experiments(name="all", jobs=1):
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
                "seed": cfg["project"]["seed"], "search_spaces": GRIDS, "selection": "largest tuned original-feature mean CV F1; stable model order breaks ties",
                "threshold": 0.5, "pca": "90% development-fold variance, fixed before scores",
                "reduction_selection": "exploratory only; original-feature candidates eligible for deployment",
                "test_status": "previously inspected; diagnostic only, independent final evaluation BLOCKED",
                "data_sha256": file_hash(resolve(cfg["paths"]["raw_data"])),
                "code_sha256": code_hash()}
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
    reduced = [row for row in experiments if row["representation"] != "original"]
    final_evaluation(frame, development_indices, test_indices, inputs, labels, cv, rows + reduced, cfg, jobs)
    write_json(out / "run_complete.json", {"protocol_sha256": file_hash(out / "protocol.json"),
                                          "selected_artifact": artifact, "code_sha256": code_hash()})
    print(json.dumps(selection, indent=2), flush=True)
    return comparison
