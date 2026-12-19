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
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_validate
from src.classification.data import load_classification_data
from src.classification.evaluate import SCORING, make_cv
from src.classification.pipeline import build_classification_pipeline
from src.classification.train import output_folder, cv_summary
from src.utils.config import load_config, resolve

def label_saved_results():
    folder = output_folder()
    for filename in ["final_results.csv", "comparison_cv.csv", "baseline_vs_tuned.csv",
                     "lr_original_pca_lda.csv", "dt_original_vs_pca.csv"]:
        path = folder / filename
        if not path.exists():
            continue
        table = pd.read_csv(path)
        if "config" not in table:
            continue
        table["ownership"] = table["config"].map(
            lambda name: "LR reference run - teammate owns LR"
            if name.startswith("LR_") else "user owns DT/RF"
        )
        table.to_csv(path, index=False)

def run():
    folder = output_folder()
    rows = pd.read_csv(folder / "final_results.csv")
    rows["preprocessing"] = "Median+StandardScaler numeric; Unknown+OneHot categorical"
    rows["representation"] = rows["config"].map(
        lambda name: "PCA" if name.endswith("PCA") else "LDA" if name.endswith("LDA") else "original"
    )
    rows.to_csv(folder / "final_results.csv", index=False)
    best = json.loads((folder / "best_params.json").read_text(encoding="utf-8"))
    seed = load_config()["project"]["seed"]
    cv = make_cv(load_config()["cv"]["n_splits"], seed)
    policies = []
    for policy in ["P1", "P2", "P3"]:
        if policy == "P1":
            saved = rows[rows.config == "RF_tuned"].iloc[0]
            record = {"policy": "P1", "cv_time_s": float(saved["cv_time_s"])}
            record.update({name: float(saved[name]) for name in saved.index if name.startswith("cv_")})
        else:
            features, labels = load_classification_data("dev", policy)
            pipeline = build_classification_pipeline("random_forest", seed, policy)
            pipeline.set_params(**best["RF_tuned"])
            started = time.perf_counter()
            scores = cross_validate(pipeline, features, labels, cv=cv, scoring=SCORING,
                                    n_jobs=-1, error_score="raise", return_train_score=True)
            record = {"policy": policy, "cv_time_s": time.perf_counter() - started, **cv_summary(scores)}
        policies.append(record)
        pd.DataFrame(policies).to_csv(folder / "feature_policy_sensitivity.csv", index=False)
        print(policy, record["cv_f1_mean"], flush=True)
    rows[rows.config.isin(["LR_baseline", "LR_tuned", "DT_baseline", "DT_tuned", "RF_baseline", "RF_tuned"])][["config", "cv_f1_mean", "test_f1"]].to_csv(folder / "baseline_vs_tuned.csv", index=False)
    rows[rows.config.isin(["LR_tuned", "LR_PCA", "LR_LDA"])].to_csv(folder / "lr_original_pca_lda.csv", index=False)
    rows[rows.config.isin(["DT_tuned", "DT_PCA"])].to_csv(folder / "dt_original_vs_pca.csv", index=False)
    rows.set_index("config")["cv_f1_mean"].plot.bar()
    plt.ylabel("Development CV F1"); plt.tight_layout(); plt.savefig(folder / "cv_f1_comparison.png"); plt.close()
    features, labels = load_classification_data("dev")
    preprocessor = build_classification_pipeline("logistic", seed).named_steps["prep"]
    matrix = preprocessor.fit_transform(features)
    pca = PCA(svd_solver="full").fit(matrix)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    table = []
    for threshold in [.90, .95, .99]:
        table.append({"variance_threshold": threshold, "components": int(np.searchsorted(cumulative, threshold) + 1)})
        plt.axhline(threshold, linestyle="--", label=f"{threshold:.0%}")
    pd.DataFrame(table).to_csv(folder / "pca_variance_components.csv", index=False)
    plt.plot(range(1, len(cumulative)+1), cumulative)
    plt.xlabel("Principal components"); plt.ylabel("Cumulative explained variance")
    plt.legend(); plt.tight_layout(); plt.savefig(folder / "pca_variance.png"); plt.close()
    model_folder = resolve("artifacts/classification/all_models")
    for name in ["DT_tuned", "RF_tuned"]:
        model = joblib.load(model_folder / (name + ".joblib"))
        importance = pd.Series(model.named_steps["model"].feature_importances_, index=model.named_steps["prep"].get_feature_names_out())
        importance.nlargest(15).sort_values().plot.barh()
        plt.tight_layout(); plt.savefig(folder / ("importance_" + name + ".png")); plt.close()
    selected = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    settings = best.get(selected["config"], {})
    (folder / "selection.txt").write_text(
        f"Selected: {selected['config']}\nPolicy: P1\nCriterion: same gap-aware one-standard-deviation rule for each tuned search, then highest development CV F1\n"
        f"CV F1: {selected['cv_f1_mean']:.6f} (std {selected['cv_f1_std']:.6f})\n"
        f"Hyperparameters: {json.dumps(settings)}\n"
        "Tuning: among settings within one fold standard deviation of top CV F1, prefer the smallest training-validation F1 gap.\n"
        "Historical holdout was inspected before this work; it was not used for selection.\n",
        encoding="utf-8"
    )
    metadata_file = resolve("artifacts/classification/metadata.json")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    metadata["matplotlib"] = plt.matplotlib.__version__
    metadata["joblib"] = joblib.__version__
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    label_saved_results()
    (folder / "environment.txt").write_text(f"Python {platform.python_version()}\nNumPy {np.__version__}\npandas {pd.__version__}\nscikit-learn {sklearn.__version__}\nmatplotlib {plt.matplotlib.__version__}\n", encoding="utf-8")
if __name__ == "__main__":
    run()
