"""Unified workflow for Task B (classification), modeled after src/regression/train.py.

Usage:
    python main.py train --task classification --model baseline
    python main.py train --task classification --model logistic
    python main.py train --task classification --model all
"""
import json
import time

import pandas as pd

from src.artifacts.saver import save_artifact
from src.utils.config import load_config, resolve
from .baseline import run_baseline
from .data import load_classification_config, load_classification_data
from .evaluate import RESULT_COLUMNS, evaluate_on_test
from .models import MODEL_NAMES
from .pca_experiment import run_reductions
from .plots import save_confusion_plot, save_roc_plot
from .tune import tune_model


def _make_row(
    model: str,
    config: str,
    n_train: int,
    params: dict,
    cv_scores: dict,
    fit_time_s: float,
    tuning_time_s: float = 0.0,
    test_scores: dict | None = None,
) -> dict:
    row = {
        "task": "classification",
        "model": model,
        "config": config,
        "representation": "original",
        "n_train": n_train,
        "params": json.dumps(params),
        **cv_scores,
        "fit_time_s": fit_time_s,
        "tuning_time_s": tuning_time_s,
    }
    if test_scores:
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "tn", "fp", "fn", "tp"):
            row[f"test_{metric}"] = test_scores[metric]
    return row


def _run_baselines(models, X_train, y_train, cfg, cls_cfg, n_jobs, out_dir):
    seed = cfg["project"]["seed"]
    n_splits = cfg["cv"]["n_splits"]
    rows, fitted = [], {}
    for name in models:
        print(f"[cv] {name} baseline ...")
        pipe, cv_scores, fit_time = run_baseline(
            name, X_train, y_train, cls_cfg=cls_cfg, n_splits=n_splits, seed=seed, n_jobs=n_jobs
        )
        print(
            f"     F1={cv_scores['cv_f1_mean']:.4f}  ROC-AUC={cv_scores['cv_roc_auc_mean']:.4f}  "
            f"({fit_time:.2f}s fit)"
        )
        rows.append(_make_row(name, "baseline", len(X_train), {}, cv_scores, fit_time))
        save_artifact(
            pipe,
            "classification",
            f"{name}_baseline",
            metadata={
                "input_columns": list(X_train.columns),
                "seed": seed,
                "cv_metrics": cv_scores,
            },
            cfg=cfg,
        )
        fitted[name] = (pipe, cv_scores, fit_time)
    table = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    table.to_csv(out_dir / "baseline_results.csv", index=False)
    print(f"[out] {out_dir / 'baseline_results.csv'}")
    return table, fitted


def run(
    model: str = "baseline",
    n_jobs: int = 1,
    n_trials: int | None = None,
    make_plots: bool = True,
    evaluate_test: bool | None = None,
):
    cfg = load_config()
    cls_cfg = load_classification_config()
    seed = cfg["project"]["seed"]
    n_splits = cfg["cv"]["n_splits"]
    out_dir = resolve(cfg["paths"]["outputs_dir"]) / "classification"
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, report = load_classification_data("dev", cfg=cfg, cls_cfg=cls_cfg)
    print(f"[data] dev rows: {report} | cancel_rate={y_train.mean():.3f}")
    (out_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if model == "baseline":
        baseline_models = list(cls_cfg.get("baseline_models", ["dummy", "logistic"]))
        table, _ = _run_baselines(baseline_models, X_train, y_train, cfg, cls_cfg, n_jobs, out_dir)
        return table

    if model not in ["dummy", "all"] + MODEL_NAMES:
        raise ValueError(f"Unknown classification model '{model}'. Choose baseline, dummy, all, or {MODEL_NAMES}.")

    if model == "dummy":
        table, _ = _run_baselines(["dummy"], X_train, y_train, cfg, cls_cfg, n_jobs, out_dir)
        return table

    target_models = MODEL_NAMES if model == "all" else [model]
    should_eval_test = (model == "all") if evaluate_test is None else evaluate_test

    rows = []
    fitted_pipes = {}
    tuned_info = {}

    if model == "all":
        print("[cv] dummy baseline ...")
        dummy_pipe, dummy_cv, dummy_time = run_baseline(
            "dummy", X_train, y_train, cls_cfg=cls_cfg, n_splits=n_splits, seed=seed, n_jobs=n_jobs
        )
        print(f"     F1={dummy_cv['cv_f1_mean']:.4f}  ROC-AUC={dummy_cv['cv_roc_auc_mean']:.4f}")
        save_artifact(
            dummy_pipe,
            "classification",
            "dummy_baseline",
            metadata={"input_columns": list(X_train.columns), "seed": seed, "cv_metrics": dummy_cv},
            cfg=cfg,
        )
        rows.append(_make_row("dummy", "baseline", len(X_train), {}, dummy_cv, dummy_time))
        fitted_pipes[("dummy", "baseline")] = dummy_pipe

    for name in target_models:
        print(f"[cv] {name} baseline ...")
        base_pipe, base_cv, base_time = run_baseline(
            name, X_train, y_train, cls_cfg=cls_cfg, n_splits=n_splits, seed=seed, n_jobs=n_jobs
        )
        print(f"     F1={base_cv['cv_f1_mean']:.4f}  ROC-AUC={base_cv['cv_roc_auc_mean']:.4f}")
        save_artifact(
            base_pipe,
            "classification",
            f"{name}_baseline",
            metadata={"input_columns": list(X_train.columns), "seed": seed, "cv_metrics": base_cv},
            cfg=cfg,
        )
        fitted_pipes[(name, "baseline")] = base_pipe

        print(f"[tune] {name} ...")
        info = tune_model(
            name, X_train, y_train, cls_cfg=cls_cfg, n_trials=n_trials,
            n_splits=n_splits, seed=seed, n_jobs=n_jobs,
        )
        tuned_pipe = info["fitted_pipeline"]
        tuned_cv = info["cv_scores"]
        print(
            f"       best={info['best_params']} | CV {info['metric']}={info['best_score']:.4f} "
            f"| tune={info['tuning_time_s']:.1f}s"
        )
        save_artifact(
            tuned_pipe,
            "classification",
            f"{name}_tuned",
            metadata={
                "input_columns": list(X_train.columns),
                "seed": seed,
                "best_params": info["best_params"],
                "cv_metrics": tuned_cv,
            },
            cfg=cfg,
        )
        (out_dir / f"{name}_best_params.json").write_text(
            json.dumps({
                "model": name,
                "best_params": info["best_params"],
                f"best_cv_{info['metric']}": info["best_score"],
                "n_trials": info["n_trials"],
                "search_space": info["search_space"],
            }, indent=2),
            encoding="utf-8",
        )
        info["trials_df"].to_csv(out_dir / f"{name}_tuning_trials.csv", index=False)

        fitted_pipes[(name, "tuned")] = tuned_pipe
        tuned_info[name] = info

        rows.append(_make_row(name, "baseline", len(X_train), {}, base_cv, base_time))
        rows.append(
            _make_row(
                name, "tuned", len(X_train), info["best_params"],
                tuned_cv, info["fit_time_s"], info["tuning_time_s"],
            )
        )

    cv_table = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    if model != "all":
        cv_table.to_csv(out_dir / f"{model}_results.csv", index=False)
    else:
        cv_table.to_csv(out_dir / "comparison_cv.csv", index=False)

        # Select best tuned model by CV F1 (tie-breaker: MODEL_NAMES order)
        tuned_rows = [r for r in rows if r["config"] == "tuned"]
        best_row = max(tuned_rows, key=lambda r: r["cv_f1_mean"])
        best_name = best_row["model"]
        selection = {
            "artifact": f"{best_name}_tuned",
            "model": best_name,
            "criterion": "highest mean dev CV F1",
            "cv_f1": best_row["cv_f1_mean"],
            "cv_roc_auc": best_row["cv_roc_auc_mean"],
            "parameters": json.loads(best_row["params"]),
        }
        save_artifact(
            tuned_info[best_name]["fitted_pipeline"],
            "classification",
            "selected_model",
            metadata=selection,
            cfg=cfg,
        )
        (out_dir / "selected_model.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        print(f"[select] {best_name}_tuned (CV F1={best_row['cv_f1_mean']:.4f})")

        print("[pca/lda] running dimensionality reduction comparisons ...")
        run_reductions(tuned_info, X_train, y_train, cfg=cfg, cls_cfg=cls_cfg, out_dir=out_dir, n_jobs=n_jobs)

    if should_eval_test:
        print("[test] evaluating frozen models on held-out test set ...")
        X_test, y_test, test_report = load_classification_data("test", allow_test=True, cfg=cfg, cls_cfg=cls_cfg)
        (out_dir / "test_cleaning_report.json").write_text(json.dumps(test_report, indent=2), encoding="utf-8")

        final_rows = []
        roc_pipes = {}
        for row in rows:
            pipe = fitted_pipes[(row["model"], row["config"])]
            t_metrics = evaluate_on_test(pipe, X_test, y_test)
            updated = dict(row)
            for m in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "tn", "fp", "fn", "tp"):
                updated[f"test_{m}"] = t_metrics[m]
            final_rows.append(updated)

            if make_plots and row["model"] != "dummy":
                label = f"{row['model']} ({row['config']})"
                roc_pipes[label] = pipe
                save_confusion_plot(
                    pipe, X_test, y_test,
                    out_dir / f"{row['model']}_{row['config']}_confusion.png",
                    f"{row['model']} {row['config']}",
                )

        if make_plots and roc_pipes:
            save_roc_plot(roc_pipes, X_test, y_test, out_dir / "roc_comparison.png")

        test_table = pd.DataFrame(final_rows).reindex(columns=RESULT_COLUMNS)
        out_name = "comparison_test.csv" if model == "all" else f"{model}_results.csv"
        test_table.to_csv(out_dir / out_name, index=False)
        print(f"[out] {out_dir / out_name}")
        return test_table

    return cv_table
