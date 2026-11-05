"""Run the imported cancellation-classification baselines on the shared dev split."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.artifacts.saver import save_artifact
from src.classification.baseline import (build_pipeline, evaluate_baselines,
                                         get_baseline_models, get_oof_proba)
from src.classification.cleaning import (handle_missing, remove_invalid_rows,
                                         standardize_text)
from src.classification.engineering import add_features
from src.classification.pipeline import make_xy
from src.data.loader import load_clean_data
from src.data.split import get_splits
from src.utils.config import load_config, load_yaml, resolve


def load_classification_data(cfg=None, class_cfg=None):
    """Return training features and labels without accessing the locked test set."""
    cfg = cfg or load_config()
    class_cfg = class_cfg or load_yaml("configs/classification.yaml")
    df = load_clean_data(cfg)
    dev_idx, _ = get_splits(cfg, df)
    dev = df.iloc[dev_idx].copy()
    before = len(dev)
    dev = standardize_text(dev)
    dev = handle_missing(dev)
    dev = remove_invalid_rows(dev, adr_max=class_cfg["cleaning"]["max_adr"])
    dev = add_features(dev)
    X, y = make_xy(dev, "classification")
    report = {"dev_rows_before_filtering": before,
              "dev_rows_after_filtering": len(dev),
              "dev_rows_removed": before - len(dev),
              "positive_rate": float(y.mean())}
    return X, y.astype(int), report


def run(model="baseline", n_jobs=1):
    """Evaluate source baselines by CV and fit requested models on dev only."""
    cfg = load_config()
    class_cfg = load_yaml("configs/classification.yaml")
    if model not in ("baseline", "all", "dummy", "logistic"):
        raise ValueError(f"Unknown classification model: {model}")
    X, y, report = load_classification_data(cfg, class_cfg)
    out = resolve(cfg["paths"]["outputs_dir"]) / "classification"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    results = evaluate_baselines(X, y, random_state=cfg["project"]["seed"],
                                 n_splits=cfg["cv"]["n_splits"], n_jobs=n_jobs,
                                 model=model)
    results.to_csv(out / "baseline_results.csv")

    models = get_baseline_models(cfg["project"]["seed"])
    selected = list(models) if model in ("baseline", "all") else [
        "Majority-class (reference)" if model == "dummy" else "Logistic Regression (baseline)"]
    for name in selected:
        if name == "Majority-class (reference)":
            continue
        pipeline = build_pipeline(models[name]).fit(X, y)
        save_artifact(pipeline, "classification", "logistic_baseline",
                      metadata={"input_columns": list(X.columns),
                                "seed": cfg["project"]["seed"],
                                "dev_rows": len(X)}, cfg=cfg)
        proba = get_oof_proba(X, y, random_state=cfg["project"]["seed"],
                              n_splits=cfg["cv"]["n_splits"], n_jobs=n_jobs)
        display = ConfusionMatrixDisplay(confusion_matrix(y, proba >= 0.5),
                                         display_labels=["Not canceled", "Canceled"])
        display.plot(cmap="Blues", values_format="d")
        plt.tight_layout()
        plt.savefig(out / "baseline_confusion_matrix.png", dpi=160)
        plt.close()
    print(results.to_string())
    print(f"[out] {out / 'baseline_results.csv'}")
    return results
