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
            for name in ["baseline_results.csv", "logistic_results.csv", "comparison_cv.csv", "comparison_test.csv", "pca_lda_cv.csv"]:
                path = out / name
                if path.exists():
                    print(f"\n=== {name} ===")
                    print(pd.read_csv(path).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Hotel booking ML project (CSE382)")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train / evaluate baseline models")
    train.add_argument("--task", required=True, choices=["regression", "classification", "clustering"])
    train.add_argument("--model", default="baseline",
                       help="regression: dummy|linear|ridge|random_forest|xgboost|baseline|all; clustering: baseline|kmeans; classification: baseline|dummy|logistic|random_forest|decision_tree|all")
    train.add_argument("--n-jobs", type=int, default=1)
    train.set_defaults(func=_train)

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
