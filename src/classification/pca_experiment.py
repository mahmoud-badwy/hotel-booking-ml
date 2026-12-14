"""PCA and LDA dimensionality-reduction experiments on DEV data."""
import json
import time

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.artifacts.saver import save_artifact
from .evaluate import RESULT_COLUMNS, cross_validate_pipeline
from .models import build_tuned_logistic_classifier
from .pipeline import build_classification_pipeline
from .plots import save_pca_variance_plot


def run_reductions(
    tuned_info: dict,
    X_train,
    y_train,
    cfg: dict,
    cls_cfg: dict,
    out_dir,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Compare original vs PCA (90% variance) vs LDA (1 component) on DEV CV."""
    seed = cfg["project"]["seed"]
    n_splits = cfg["cv"]["n_splits"]
    rows = []

    for name in ("logistic", "decision_tree"):
        if name not in tuned_info:
            continue
        info = tuned_info[name]
        best_params = info["best_params"]

        # Build scaled reference pipeline (PCA/LDA require standardized features)
        if name == "logistic":
            clf = build_tuned_logistic_classifier(best_params, seed=seed)
            orig_pipe = info["fitted_pipeline"]
        else:
            clf = None
            orig_pipe = build_classification_pipeline(
                model_name=name, cls_cfg=cls_cfg, seed=seed, params=best_params, scale=True
            )
            orig_pipe.fit(X_train, y_train)

        n_orig = len(orig_pipe.named_steps["preprocessor"].named_steps["columns"].get_feature_names_out())
        rows.append({
            "task": "classification",
            "model": name,
            "config": "tuned",
            "representation": "original",
            "n_train": len(X_train),
            "params": json.dumps(best_params),
            "components": n_orig,
            **info["cv_scores"],
            "tuning_time_s": info["tuning_time_s"],
        })

        options = {"pca": PCA(n_components=0.9, svd_solver="full")}
        if name == "logistic":
            save_pca_variance_plot(orig_pipe, X_train, out_dir)
            options["lda"] = LinearDiscriminantAnalysis(n_components=1)

        for method, reducer in options.items():
            red_clf = build_tuned_logistic_classifier(best_params, seed=seed) if name == "logistic" else None
            red_params = None if name == "logistic" else best_params
            red_pipe = build_classification_pipeline(
                model_name=name,
                cls_cfg=cls_cfg,
                seed=seed,
                params=red_params,
                scale=True,
                reduction=reducer,
                classifier=red_clf,
            )
            cv_scores = cross_validate_pipeline(red_pipe, X_train, y_train, n_splits=n_splits, seed=seed, n_jobs=n_jobs)
            t0 = time.perf_counter()
            red_pipe.fit(X_train, y_train)
            fit_time = time.perf_counter() - t0
            n_comp = len(red_pipe.named_steps["reduction"].explained_variance_ratio_)

            rows.append({
                "task": "classification",
                "model": name,
                "config": "tuned",
                "representation": method,
                "n_train": len(X_train),
                "params": json.dumps(best_params),
                "components": int(n_comp),
                **cv_scores,
                "fit_time_s": fit_time,
                "tuning_time_s": 0.0,
            })
            save_artifact(
                red_pipe,
                "classification",
                f"{name}_{method}",
                metadata={"representation": method, "components": int(n_comp), "params": best_params},
                cfg=cfg,
            )

    cols = RESULT_COLUMNS[:6] + ["components"] + RESULT_COLUMNS[6:20]
    table = pd.DataFrame(rows).reindex(columns=cols)
    table.to_csv(out_dir / "pca_lda_cv.csv", index=False)
    return table
