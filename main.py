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


def _tune(args):
    if args.task == "regression":
        from src.regression.tune import run_tuning
        run_tuning(model=args.model, n_jobs=args.n_jobs, n_iter_override=args.n_iter)
    else:
        raise SystemExit(f"Tuning for '{args.task}' is not implemented yet.")


def _pca(args):
    if args.task == "regression":
        from src.regression.pca_experiment import run_pca_experiment
        models = args.models.split(",") if args.models else None
        run_pca_experiment(models=models, variance_threshold=args.variance, n_jobs=args.n_jobs)
    else:
        raise SystemExit(f"PCA experiment for '{args.task}' is not implemented yet.")


def _evaluate(args):
    if args.task == "regression":
        from src.regression.final_eval import run_final_evaluation
        run_final_evaluation()
    else:
        raise SystemExit(f"Final evaluation for '{args.task}' is not implemented yet.")


def _predict(args):
    if args.task == "regression":
        import json
        from src.regression.predict import predict_adr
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
    else:
        raise SystemExit(f"Predict for '{args.task}' is not implemented yet.")


def main():
    parser = argparse.ArgumentParser(description="Hotel booking ML project (CSE382)")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train / evaluate baseline models")
    train.add_argument("--task", required=True, choices=["regression", "classification", "clustering"])
    train.add_argument("--model", default="baseline",
                       help="regression: dummy|linear|ridge|random_forest|xgboost|knn|mlp|baseline|all; clustering: baseline|kmeans; classification: baseline|dummy|logistic|all")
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
    pca.add_argument("--variance", type=float, default=0.95)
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

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
