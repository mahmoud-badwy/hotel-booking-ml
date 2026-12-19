import time
import warnings
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

def search_plan(name, best):
    if name == "LR_tuned":
        return "grid", {"model__C": [0.01, 0.1, 1, 10, 100],
                        "model__class_weight": [None, "balanced"]}, 10
    if name == "DT_tuned":
        space = {"model__max_depth": [3, 5, 8, 12, 16, 20, None],
                 "model__min_samples_leaf": [1, 5, 10, 20, 50],
                 "model__min_samples_split": [2, 10, 20],
                 "model__criterion": ["gini", "entropy"],
                 "model__class_weight": [None, "balanced"]}
        return "random", space, 30
    if name == "RF_tuned":
        space = {"model__n_estimators": [100, 200],
                 "model__max_depth": [10, 20, 30, None],
                 "model__min_samples_leaf": [1, 2, 5, 10],
                 "model__max_features": ["sqrt", 0.3],
                 "model__class_weight": [None, "balanced"]}
        return "random", space, 15
    if name == "LR_PCA":
        values = list(dict.fromkeys([best["LR_tuned"]["model__C"], 0.1, 1, 10]))
        return "grid", {"model__C": values, "reduction__n_components": [0.90, 0.95, 0.99]}, len(values) * 3
    if name == "DT_PCA":
        depth = list(dict.fromkeys([best["DT_tuned"]["model__max_depth"], 5, 10]))
        leaf = list(dict.fromkeys([best["DT_tuned"]["model__min_samples_leaf"], 20]))
        if len(depth) * len(leaf) * 2 < 8:
            depth = list(dict.fromkeys(depth + [20]))
            leaf = list(dict.fromkeys(leaf + [5]))
        while len(depth) * len(leaf) * 2 > 12:
            if len(depth) > 2:
                depth.pop()
            else:
                leaf.pop()
        return "grid", {"model__max_depth": depth, "model__min_samples_leaf": leaf,
                        "reduction__n_components": [0.95, 0.99]}, len(depth) * len(leaf) * 2
    if name == "LR_LDA":
        values = list(dict.fromkeys([best["LR_tuned"]["model__C"], 0.01, 0.1, 1, 10, 100]))
        return "grid", {"model__C": values}, len(values)

def run_search(name, pipeline, features, labels, seed, cv, folder, save_json, method, space, count):
    if method == "grid":
        search = GridSearchCV(pipeline, space, scoring="f1", cv=cv, refit=False,
                              n_jobs=-1, error_score="raise")
    else:
        search = RandomizedSearchCV(pipeline, space, n_iter=count, random_state=seed,
                                    scoring="f1", cv=cv, refit=False, n_jobs=-1,
                                    error_score="raise")
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(features, labels)
    tuning_time = time.perf_counter() - started
    if caught:
        save_json(folder / ("warnings_" + name + ".json"), [str(item.message) for item in caught])
    pd.DataFrame(search.cv_results_).to_csv(folder / ("tuning_results_" + name + ".csv"), index=False)
    chosen = search.best_index_
    plan = {"method": method, "space": space, "candidates": len(search.cv_results_["params"]), "scoring": "f1"}
    if name == "RF_tuned":
        scores = search.cv_results_["mean_test_score"]
        limit = search.best_score_ - search.cv_results_["std_test_score"][chosen]
        close = [index for index, score in enumerate(scores) if score >= limit]
        chosen = max(close, key=lambda index: (
            search.cv_results_["params"][index]["model__min_samples_leaf"],
            -search.cv_results_["params"][index]["model__n_estimators"],
            scores[index],
        ))
        plan["selection_rule"] = "Among settings within one fold standard deviation of the highest CV F1, use the largest minimum leaf and then fewer trees."
    settings = search.cv_results_["params"][chosen]
    return clone(pipeline).set_params(**settings), settings, tuning_time, plan, float(search.cv_results_["mean_test_score"][chosen])
