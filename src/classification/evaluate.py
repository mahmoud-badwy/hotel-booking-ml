import json

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, make_scorer, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}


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


def summarize_cv(scores):
    summary = {}
    for metric in SCORING:
        values = scores["test_" + metric]
        summary[metric] = values.mean()
        summary[metric + "_std"] = values.std()
    return summary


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
