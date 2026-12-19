import time
import warnings

import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV


def search_plan(name):
    if name == "LR_tuned":
        return "grid", {"model__C": [0.01, 0.1, 1], "model__class_weight": [None, "balanced"]}, 6
    if name == "DT_tuned":
        return "random", {
            "model__max_depth": [3, 5, 8, 10, 12],
            "model__min_samples_leaf": [20, 50, 100, 200],
            "model__min_samples_split": [40, 100, 200, 400],
            "model__ccp_alpha": loguniform(1e-6, 1e-2),
            "model__class_weight": [None, "balanced"],
        }, 20
    if name == "RF_tuned":
        return "random", {
            "model__n_estimators": [200, 300],
            "model__max_depth": [6, 8, 10, 12, 14],
            "model__min_samples_leaf": [20, 40, 60, 100],
            "model__max_features": ["sqrt", "log2", 0.2],
            "model__max_samples": [0.5, 0.65, 0.8],
            "model__class_weight": [None, "balanced"],
        }, 15
    if name == "LR_PCA":
        return "grid", {"model__C": [0.01, 0.1, 1], "reduction__n_components": [0.95, 0.99]}, 6
    if name == "DT_PCA":
        return "grid", {"model__max_depth": [5, 8, 10],
                        "model__min_samples_leaf": [20, 50],
                        "reduction__n_components": [0.95, 0.99]}, 12
    if name == "LR_LDA":
        return "grid", {"model__C": [0.01, 0.1, 1]}, 3
    raise ValueError(name)


def choose_candidate(results):
    best = results["mean_test_f1"].argmax()
    limit = results["mean_test_f1"][best] - results["std_test_f1"][best]
    close = [index for index, score in enumerate(results["mean_test_f1"]) if score >= limit]
    valid = [index for index in close if
             results["mean_train_f1"][index] - results["mean_test_f1"][index] <= 0.05 and
             results["mean_train_roc_auc"][index] - results["mean_test_roc_auc"][index] <= 0.05]
    options = valid or close
    return min(options, key=lambda index: (
        max(0, results["mean_train_f1"][index] - results["mean_test_f1"][index]),
        results["params"][index].get("model__max_depth") or 1000,
        -results["params"][index].get("model__min_samples_leaf", 0),
        -results["mean_test_f1"][index],
    ))


def run_search(name, pipeline, features, labels, seed, cv, folder, save_json, method, space, count):
    arguments = dict(scoring={"f1": "f1", "roc_auc": "roc_auc"}, cv=cv,
                     refit=choose_candidate, return_train_score=True,
                     n_jobs=-1, error_score="raise")
    if method == "grid":
        search = GridSearchCV(pipeline, space, **arguments)
    else:
        search = RandomizedSearchCV(pipeline, space, n_iter=count, random_state=seed, **arguments)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(features, labels)
    tuning_time = time.perf_counter() - started
    if caught:
        save_json(folder / ("warnings_" + name + ".json"), [str(item.message) for item in caught])
    pd.DataFrame(search.cv_results_).to_csv(folder / ("tuning_results_" + name + ".csv"), index=False)
    chosen = search.best_index_
    recorded_space = {key: "loguniform(1e-6, 1e-2)" if key == "model__ccp_alpha" else values
                      for key, values in space.items()}
    plan = {"method": method, "space": recorded_space, "candidates": len(search.cv_results_["params"]),
            "scoring": "f1", "selection_rule": "Within one fold standard deviation of best CV F1, choose smallest train-CV F1 gap among candidates meeting both 0.05 gap limits when possible."}
    return clone(search.best_estimator_), search.best_params_, tuning_time, plan, float(search.cv_results_["mean_test_f1"][chosen])
