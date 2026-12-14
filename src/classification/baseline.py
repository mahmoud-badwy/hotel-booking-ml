import time

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate

from src.features.classification_features import historical_inputs
from src.utils.config import load_config
from .data import data
from .evaluate import SCORING, folds, summarize_cv
from .models import get_model
from .pipeline import pipeline
from .report import folder


def fit_baseline(name, inputs, labels, seed, results):
    model = pipeline(get_model(name, seed))
    defaults = model.get_params()
    parameters = {key: defaults[key] for key in results["params"][0]}
    index = results["params"].index(parameters)
    start = time.perf_counter()
    model.fit(inputs, labels)
    return model, index, time.perf_counter() - start


def preliminary(model, n_jobs):
    if model not in ["baseline", "dummy", "logistic"]:
        raise ValueError("Choose baseline, dummy, logistic or all")
    cfg = load_config()
    frame, development, _ = data(cfg)
    inputs = historical_inputs(frame.iloc[development])
    labels = frame.iloc[development]["IsCanceled"]
    cv = folds(inputs, labels, cfg)
    candidates = {"dummy": DummyClassifier(strategy="most_frequent"),
                  "logistic": get_model("logistic", cfg["project"]["seed"])}
    rows = []
    for name, classifier in candidates.items():
        if model in ["baseline", name]:
            scores = cross_validate(pipeline(classifier), inputs, labels, cv=cv,
                                    scoring=SCORING, n_jobs=n_jobs, error_score="raise")
            rows.append({"model": name, **summarize_cv(scores)})
    table = pd.DataFrame(rows)
    table.to_csv(folder(cfg) / "preliminary.csv", index=False)
    print(table.to_string(index=False))
    return table
