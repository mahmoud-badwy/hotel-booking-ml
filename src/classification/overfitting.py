import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, validation_curve

from src.classification.data import load_classification_data
from src.classification.evaluate import make_cv
from src.classification.pipeline import build_classification_pipeline
from src.utils.config import resolve


def save_curve(path, values, training, validation, label):
    plt.figure()
    plt.plot(values, training.mean(axis=1), marker="o", label="Training F1")
    plt.plot(values, validation.mean(axis=1), marker="o", label="Validation F1")
    plt.xlabel(label)
    plt.ylabel("F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def run():
    folder = resolve("outputs/classification")
    folder.mkdir(parents=True, exist_ok=True)
    features, labels = load_classification_data("dev")
    settings = json.loads(resolve("outputs/classification/rework/best_params.json").read_text(encoding="utf-8"))
    folds = make_cv(5, 42)
    for name, family in [("DT_tuned", "decision_tree"), ("RF_tuned", "random_forest")]:
        model = build_classification_pipeline(family, 42, "P1")
        model.set_params(**settings[name])
        ranges = {"model__max_depth": [6, 8, 10, 12, 14] if family == "random_forest" else [3, 5, 8, 10, 12],
                  "model__min_samples_leaf": [20, 40, 60, 100] if family == "random_forest" else [20, 50, 100, 200]}
        for parameter, values in ranges.items():
            training, validation = validation_curve(
                model, features, labels, param_name=parameter, param_range=values,
                cv=folds, scoring="f1", n_jobs=-1, error_score="raise")
            save_curve(folder / f"{name}_{parameter.split('__')[-1]}_curve.png",
                       values, training, validation, parameter.split("__")[-1])
        sizes, training, validation = learning_curve(
            model, features, labels, train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0],
            cv=folds, scoring="f1", n_jobs=-1, error_score="raise")
        save_curve(folder / f"{name}_learning_curve.png", sizes, training, validation, "Training rows")


if __name__ == "__main__":
    run()
