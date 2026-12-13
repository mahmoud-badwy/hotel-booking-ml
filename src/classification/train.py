import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate

from src.classification import final_m2 as experiment
from src.utils.config import load_config


def run(model="baseline", n_jobs=1):
    if model == "all":
        return experiment.run("all", n_jobs)
    if model not in ["baseline", "dummy", "logistic"]:
        raise ValueError("Choose baseline, dummy, logistic or all")
    cfg = load_config()
    frame, development, _ = experiment.data(cfg)
    inputs = experiment.historical_inputs(frame.iloc[development])
    labels = frame.iloc[development]["IsCanceled"]
    cv = experiment.folds(inputs, labels, cfg)
    candidates = {"dummy": DummyClassifier(strategy="most_frequent"),
                  "logistic": experiment.models(cfg["project"]["seed"])["logistic"]}
    rows = []
    for name, classifier in candidates.items():
        if model in ["baseline", name]:
            scores = cross_validate(experiment.pipeline(classifier), inputs, labels, cv=cv,
                                    scoring=experiment.SCORING, n_jobs=n_jobs, error_score="raise")
            rows.append({"model": name, **experiment.summarize_cv(scores)})
    table = pd.DataFrame(rows)
    table.to_csv(experiment.folder(cfg) / "preliminary.csv", index=False)
    print(table.to_string(index=False))
    return table
