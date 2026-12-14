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
    from src.classification.report import folder
    from src.classification.train import run_experiments
    from src.utils.config import load_config

    if args.action == "train":
        run_experiments(args.model, args.n_jobs)
    elif args.action == "analyze":
        from src.classification.analysis import analyze
        analyze()
    elif args.action == "predict":
        if not args.booking:
            raise SystemExit("Provide --booking FILE.json")
        with open(args.booking, encoding="utf-8") as file:
            print(json.dumps(predict(json.load(file)), indent=2))
    else:
        out = folder(load_config())
        if not (out / "run_complete.json").exists():
            raise SystemExit("Run python main.py classification --action train first")
        print((out / "selected_model.json").read_text())
        if args.action == "tuning":
            for model in MODEL_NAMES:
                table = pd.read_csv(out / (model + "_search.csv"))
                print(model, table[["params", "mean_test_f1", "rank_test_f1"]].to_string(index=False))
        else:
            print((out / "data_audit.json").read_text())
            for name in ["comparison_cv.csv", "comparison_historical_holdout.csv", "pca_lda_cv.csv"]:
                print(name, pd.read_csv(out / name).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Hotel booking ML project (CSE382)")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train / evaluate models")
    train.add_argument("--task", required=True, choices=["regression", "classification", "clustering"])
    train.add_argument("--model", default="baseline",
                       help="regression: dummy|linear|ridge|random_forest|xgboost|baseline|all; clustering: baseline|kmeans; classification: baseline|dummy|logistic|all")
    train.add_argument("--n-jobs", type=int, default=1)
    train.set_defaults(func=_train)

    classification = sub.add_parser("classification", help="Final classification experiments and inference")
    classification.add_argument("--action", required=True, choices=["analyze", "train", "results", "tuning", "predict"])
    classification.add_argument("--model", default="all", choices=["all", "logistic", "random_forest", "decision_tree"])
    classification.add_argument("--n-jobs", type=int, default=1)
    classification.add_argument("--booking")
    classification.set_defaults(func=_classification)

    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
