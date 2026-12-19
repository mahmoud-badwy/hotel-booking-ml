import json
import platform
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix,
                             classification_report)
from sklearn.model_selection import cross_validate

from src.classification.data import load_classification_data
from src.classification.evaluate import SCORING, classification_metrics, make_cv
from src.classification.pipeline import build_classification_pipeline
from src.classification.tune import run_search, search_plan
from src.classification.baseline import baseline_scores
from src.features.classification_features import EXCLUDED, NUMERIC, P1
from src.utils.config import load_config, resolve

CONFIGS = ["LR_baseline", "DT_baseline", "RF_baseline", "LR_tuned", "DT_tuned",
           "RF_tuned", "LR_PCA", "DT_PCA", "LR_LDA"]
FAMILIES = {"LR": "logistic", "DT": "decision_tree", "RF": "random_forest"}

def output_folder():
    folder = resolve("outputs/classification/rework")
    folder.mkdir(parents=True, exist_ok=True)
    return folder

def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

def cv_summary(scores):
    result = {}
    for name in SCORING:
        values = scores["test_" + name]
        result["cv_" + name + "_mean"] = float(np.mean(values))
        result["cv_" + name + "_std"] = float(np.std(values))
        if "train_" + name in scores:
            result["train_" + name + "_mean"] = float(np.mean(scores["train_" + name]))
            result["gap_" + name] = result["train_" + name + "_mean"] - result["cv_" + name + "_mean"]
    result["cv_fit_time_s"] = float(np.mean(scores["fit_time"]))
    return result

def prepare_model(name, seed, best):
    family = FAMILIES[name.split("_")[0]]
    reduction = "pca" if name.endswith("PCA") else "lda" if name.endswith("LDA") else None
    pipeline = build_classification_pipeline(family, seed, "P1", reduction)
    if name == "LR_PCA" or name == "LR_LDA":
        pipeline.set_params(**best["LR_tuned"])
    if name == "DT_PCA":
        pipeline.set_params(**best["DT_tuned"])
    return pipeline

def evaluate_config(name, features, labels, seed, cv, best, folder):
    pipeline = prepare_model(name, seed, best)
    if name.endswith("baseline"):
        print(name, "baseline", flush=True)
        return pipeline, {}, 0.0, None
    method, space, count = search_plan(name)
    fitted, settings, duration, plan, score = run_search(
        name, pipeline, features, labels, seed, cv, folder, save_json,
        method, space, count
    )
    best[name] = settings
    print(name, "candidates", plan["candidates"], "best F1", score, flush=True)
    return fitted, settings, duration, plan

def run(model="all", n_jobs=1):
    if model not in ("all", "baseline"):
        raise ValueError("Run all nine configurations with --model all")
    seed = load_config()["project"]["seed"]
    folds = load_config()["cv"]["n_splits"]
    cv = make_cv(folds, seed)
    folder = output_folder()
    features, labels = load_classification_data("dev")
    best = {}
    plans = {}
    rows = []
    for name in CONFIGS if model == "all" else CONFIGS[:3]:
        pipeline, settings, tuning_time, plan = evaluate_config(name, features, labels, seed, cv, best, folder)
        if plan:
            plans[name] = plan
        started = time.perf_counter()
        scores = baseline_scores(clone(pipeline), features, labels, cv) if name.endswith("baseline") else cross_validate(
            clone(pipeline), features, labels, cv=cv, scoring=SCORING, n_jobs=-1,
            error_score="raise", return_train_score=True)
        cv_time = time.perf_counter() - started
        summary = cv_summary(scores)
        row = {"config": name, "policy": "P1", "params": json.dumps(settings, default=str),
               "tuning_time_s": tuning_time, "cv_time_s": cv_time, **summary}
        rows.append(row)
        pd.DataFrame(rows).to_csv(folder / "comparison_cv.csv", index=False)
        gap_table = pd.DataFrame(rows)[["config", "train_f1_mean", "cv_f1_mean", "gap_f1",
                                        "train_roc_auc_mean", "cv_roc_auc_mean", "gap_roc_auc"]]
        gap_table["overfit"] = (gap_table["gap_f1"] > 0.05) | (gap_table["gap_roc_auc"] > 0.05)
        gap_table.to_csv(resolve("outputs/classification/overfitting_report.csv"), index=False)
        save_json(folder / "best_params.json", best)
        save_json(folder / "search_spaces.json", plans)
        print(name, "CV F1", summary["cv_f1_mean"], flush=True)
    if model == "baseline":
        return pd.DataFrame(rows)
    winner = sorted(rows, key=lambda row: (-row["cv_f1_mean"], row["cv_f1_std"]))[0]
    save_json(folder / "selection.json", winner)
    (folder / "selection.txt").write_text(f"Selected {winner['config']} with P1 by highest development CV F1 after each search's gap rule ({winner['cv_f1_mean']:.6f}).\n", encoding="utf-8")
    table = finish(rows, best, winner, features, labels, seed, folder)
    from src.classification.postprocess import run as save_extra_results
    save_extra_results()
    return table

def finish(rows, best, winner, features, labels, seed, folder):
    test_features, test_labels = load_classification_data("test")
    artifact_folder = resolve("artifacts/classification")
    model_folder = artifact_folder / "all_models"
    model_folder.mkdir(parents=True, exist_ok=True)
    curves = {}
    for row in rows:
        name = row["config"]
        pipeline = prepare_model(name, seed, best)
        if name in best:
            pipeline.set_params(**best[name])
        started = time.perf_counter()
        pipeline.fit(features, labels)
        row["fit_time_s"] = time.perf_counter() - started
        transformed = pipeline.named_steps["prep"].transform(features.iloc[:1])
        row["preprocessed_features"] = transformed.shape[1]
        reducer = pipeline.named_steps["reduction"]
        row["components"] = int(getattr(reducer, "n_components_", reducer.n_components)) if reducer != "passthrough" else transformed.shape[1]
        if name.endswith("PCA"):
            row["explained_variance"] = float(reducer.explained_variance_ratio_.sum())
        elif name.endswith("LDA"):
            row["explained_variance"] = float(reducer.explained_variance_ratio_.sum())
        else:
            row["explained_variance"] = np.nan
        joblib.dump(pipeline, model_folder / (name + ".joblib"), compress=3)
        predictions = pipeline.predict(test_features)
        probabilities = pipeline.predict_proba(test_features)[:, 1]
        metrics = classification_metrics(test_labels, predictions, probabilities)
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "tn", "fp", "fn", "tp"):
            row["test_" + key] = metrics[key]
        curves[name] = probabilities
        display = ConfusionMatrixDisplay(confusion_matrix(test_labels, predictions, labels=[0, 1]))
        display.plot()
        plt.title(name)
        plt.savefig(folder / ("confusion_matrix_" + name + ".png"))
        plt.close()
        pd.DataFrame(rows).to_csv(folder / "final_results.csv", index=False)
        print(name, "historical F1", metrics["f1"], flush=True)
    selected = joblib.load(model_folder / (winner["config"] + ".joblib"))
    joblib.dump(selected, artifact_folder / "best_pipeline.joblib", compress=3)
    selected_row = next(row for row in rows if row["config"] == winner["config"])
    options = {name: sorted(features[name].dropna().astype(str).unique().tolist())
               for name in P1 if name not in NUMERIC}
    save_json(artifact_folder / "metadata.json", {"selected_model": winner["config"], "policy": "P1", "features": P1, "excluded": EXCLUDED, "hyperparameters": best.get(winner["config"], {}), "seed": seed, "development_size": len(features), "cv_metrics": {key: value for key, value in selected_row.items() if key.startswith("cv_")}, "train_metrics": {key: value for key, value in selected_row.items() if key.startswith("train_") or key.startswith("gap_")}, "search_space": json.loads((folder / "search_spaces.json").read_text(encoding="utf-8")), "test_metrics": {key: value for key, value in selected_row.items() if key.startswith("test_")}, "options": options, "python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__})
    (folder / "classification_report.txt").write_text(classification_report(test_labels, selected.predict(test_features)), encoding="utf-8")
    for kind, display_type, filename in [("roc", RocCurveDisplay, "roc_curves.png"), ("pr", PrecisionRecallDisplay, "pr_curves.png")]:
        fig, ax = plt.subplots()
        for name, probability in curves.items():
            display_type.from_predictions(test_labels, probability, name=name, ax=ax)
        fig.savefig(folder / filename)
        plt.close(fig)
    pd.DataFrame(rows).to_csv(folder / "final_results.csv", index=False)
    return pd.DataFrame(rows)


