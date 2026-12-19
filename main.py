"""Project CLI. Each task member registers a handler for their task below."""
import argparse


def _train(args):
    if args.task == "regression":
        from src.regression.train import run
        run(model=args.model, n_jobs=args.n_jobs)
    elif args.task == "clustering":
        from src.clustering.train import run

        run(model=args.model, n_jobs=args.n_jobs)
    elif args.task == "classification":
        from src.classification.train import run

        run(model=args.model, n_jobs=args.n_jobs)
    else:
        raise SystemExit(f"Task '{args.task}' is not implemented yet.")


def _classification(args):
    import json
    import pandas as pd
    from src.classification.models import MODEL_NAMES
    from src.classification.predict import predict
    from src.classification.train import run
    from src.utils.config import load_config, resolve

    if args.action == "train":
        run(model=args.model, n_jobs=args.n_jobs, n_trials=args.n_trials)
    elif args.action == "analyze":
        from src.classification.analysis import analyze
        analyze()
    elif args.action == "predict":
        if not args.booking:
            raise SystemExit("Provide --booking FILE.json")
        with open(args.booking, encoding="utf-8") as file:
            print(json.dumps(predict(json.load(file)), indent=2))
    else:
        out = resolve(load_config()["paths"]["outputs_dir"]) / "classification"
        if not out.exists():
            raise SystemExit("Run python main.py train --task classification --model all first")
        if args.action == "tuning":
            for model in MODEL_NAMES:
                best_path = out / f"{model}_best_params.json"
                if best_path.exists():
                    print(f"=== {model} ===")
                    print(best_path.read_text(encoding="utf-8"))
        else:
            sel = out / "selected_model.json"
            if sel.exists():
                print(sel.read_text(encoding="utf-8"))
            for name in [
                "baseline_results.csv",
                "logistic_results.csv",
                "decision_tree_results.csv",
                "random_forest_results.csv",
                "comparison_cv.csv",
                "comparison_test.csv",
                "pca_lda_cv.csv",
            ]:
                path = out / name
                if path.exists():
                    print(f"\n=== {name} ===")
                    print(pd.read_csv(path).to_string(index=False))


def _tune(args):
    if args.task == "regression":
        from src.regression.train import run_tuning
        run_tuning(model=args.model, n_jobs=args.n_jobs, n_iter_override=args.n_iter)
    elif args.task == "classification":
        from src.classification.train import run
        run(model=args.model, n_jobs=args.n_jobs, n_trials=args.n_iter, evaluate_test=False)
    else:
        raise SystemExit(f"Tuning for '{args.task}' is not implemented yet.")


def _pca(args):
    if args.task == "regression":
        from src.regression.train import run_pca_experiment
        models = args.models.split(",") if args.models else None
        run_pca_experiment(models=models, variance_threshold=args.variance, n_jobs=args.n_jobs)
    elif args.task == "classification":
        from src.classification.data import load_classification_config, load_classification_data
        from src.classification.models import MODEL_NAMES
        from src.classification.pca_experiment import run_reductions
        from src.classification.tune import tune_model
        from src.utils.config import load_config, resolve

        cfg = load_config()
        cls_cfg = load_classification_config()
        out_dir = resolve(cfg["paths"]["outputs_dir"]) / "classification"
        out_dir.mkdir(parents=True, exist_ok=True)
        X_train, y_train, _ = load_classification_data("dev", cfg=cfg, cls_cfg=cls_cfg)
        models = args.models.split(",") if args.models else MODEL_NAMES
        tuned_info = {
            name: tune_model(
                name, X_train, y_train, cls_cfg=cls_cfg,
                n_splits=cfg["cv"]["n_splits"], seed=cfg["project"]["seed"], n_jobs=args.n_jobs,
            )
            for name in models
        }
        run_reductions(tuned_info, X_train, y_train, cfg=cfg, cls_cfg=cls_cfg, out_dir=out_dir, n_jobs=args.n_jobs)
    else:
        raise SystemExit(f"PCA experiment for '{args.task}' is not implemented yet.")


def _evaluate(args):
    if args.task == "regression":
        from src.regression.evaluate import run_final_evaluation
        run_final_evaluation()
    elif args.task == "classification":
        from src.classification.train import run
        run(model="all", evaluate_test=True)
    else:
        raise SystemExit(f"Final evaluation for '{args.task}' is not implemented yet.")


def _predict(args):
    if args.task == "regression":
        import json
        from src.regression.pipeline import predict_adr
        if args.input_json:
            payload = json.loads(args.input_json)
        else:
            payload = {
                "LeadTime": 30, "ArrivalDateYear": 2017, "ArrivalDateMonth": "July",
                "ArrivalDateDayOfMonth": 15, "StaysInWeekendNights": 1, "StaysInWeekNights": 2,
                "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
                "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
                "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0,
                "ReservedRoomType": "A", "DepositType": "No Deposit", "Agent": "9",
                "Company": None, "CustomerType": "Transient",
            }
        preds, meta = predict_adr(payload, model_name=args.artifact)
        print(f"Artifact: {args.artifact} (selected={meta.get('selected_model', meta.get('name'))})")
        print(f"Predicted ADR: {preds[0]:.2f} EUR/night")
    elif args.task == "classification":
        import json
        from src.classification.predict import predict
        payload = json.loads(args.input_json) if args.input_json else {
            "LeadTime": 30, "ArrivalDateMonth": "July",
            "ArrivalDateWeekNumber": 28, "ArrivalDateDayOfMonth": 15,
            "StaysInWeekendNights": 1, "StaysInWeekNights": 2,
            "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
            "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
            "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0,
            "ReservedRoomType": "A", "DepositType": "No Deposit", "Agent": "9",
            "Company": None, "CustomerType": "Transient",
        }
        artifact = "selected_model" if args.artifact == "final_model" else args.artifact
        print(json.dumps(predict(payload, model_name=artifact), indent=2))
    else:
        raise SystemExit(f"Predict for '{args.task}' is not implemented yet.")


def main():
    parser = argparse.ArgumentParser(description="Hotel booking ML project (CSE382)")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train / evaluate baseline models")
    train.add_argument("--task", required=True, choices=["regression", "classification", "clustering"])
    train.add_argument("--model", default="baseline",
                       help="regression: dummy|linear|ridge|random_forest|xgboost|knn|mlp|baseline|all; clustering: all|baseline; classification: baseline|dummy|logistic|random_forest|decision_tree|all")
    train.add_argument("--n-jobs", type=int, default=1)
    train.set_defaults(func=_train)

    tune = sub.add_parser("tune", help="hyperparameter tuning on dev set")
    tune.add_argument("--task", required=True, choices=["regression", "classification", "clustering"])
    tune.add_argument("--model", default="all", help="model name or 'all'")
    tune.add_argument("--n-iter", type=int, default=None)
    tune.add_argument("--n-jobs", type=int, default=1)
    tune.set_defaults(func=_tune)

    pca = sub.add_parser("pca", help="PCA dimensionality reduction comparison")
    pca.add_argument("--task", required=True, choices=["regression", "classification"])
    pca.add_argument("--models", default=None, help="comma-separated model names")
    pca.add_argument("--variance", type=float, default=0.99)
    pca.add_argument("--n-jobs", type=int, default=1)
    pca.set_defaults(func=_pca)

    evaluate = sub.add_parser("evaluate", help="select best model and run one-time test evaluation")
    evaluate.add_argument("--task", required=True, choices=["regression", "classification"])
    evaluate.set_defaults(func=_evaluate)

    predict = sub.add_parser("predict", help="run inference using saved artifact")
    predict.add_argument("--task", required=True, choices=["regression", "classification"])
    predict.add_argument("--artifact", default="final_model")
    predict.add_argument("--input-json", default=None, help="JSON string of booking features")
    predict.set_defaults(func=_predict)

    classification = sub.add_parser("classification", help="Classification analysis, tuning, results, and inference")
    classification.add_argument("--action", required=True, choices=["analyze", "train", "results", "tuning", "predict"])
    classification.add_argument("--model", default="all", choices=["all", "baseline", "dummy", "logistic", "random_forest", "decision_tree"])
    classification.add_argument("--n-jobs", type=int, default=1)
    classification.add_argument("--n-trials", type=int, default=None)
    classification.add_argument("--booking")
    classification.set_defaults(func=_classification)

    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
