import json
import time

import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_validate

from src.artifacts.loader import load_artifact
from src.artifacts.saver import save_artifact
from .evaluate import SCORING, summarize_cv
from .plots import save_variance
from .report import folder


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
