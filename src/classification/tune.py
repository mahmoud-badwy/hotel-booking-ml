import time

import pandas as pd
from sklearn.model_selection import GridSearchCV

from .evaluate import SCORING
from .models import get_model
from .pipeline import pipeline

GRIDS = {
    "logistic": {
        "model__C": [0.1, 1, 10],
        "model__class_weight": [None, "balanced"],
    },
    "random_forest": {
        "model__n_estimators": [50, 100],
        "model__max_depth": [None, 8],
        "model__class_weight": [None, "balanced"],
    },
    "decision_tree": {
        "model__max_depth": [None, 4, 8],
        "model__min_samples_leaf": [1, 10],
        "model__class_weight": [None, "balanced"],
    },
}


def tune(name, inputs, labels, cv, seed, jobs, out):
    model = pipeline(get_model(name, seed))
    search = GridSearchCV(model, GRIDS[name], scoring=SCORING, refit="f1",
                          cv=cv, n_jobs=jobs, error_score="raise")
    start = time.perf_counter()
    search.fit(inputs, labels)
    elapsed = time.perf_counter() - start
    pd.DataFrame(search.cv_results_).to_csv(out / (name + "_search.csv"), index=False)
    print(name, search.best_params_, "CV F1", search.best_score_, flush=True)
    return search, elapsed
