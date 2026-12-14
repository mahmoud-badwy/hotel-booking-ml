"""Model registry for Task B (classification), modeled after src/regression/models."""
import inspect

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# scikit-learn >= 1.10 replaced LogisticRegression(penalty, C) with (l1_ratio, alpha=1/C)
# and deprecated 'liblinear' (removed in 1.12).
_NEW_LOGREG_API = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def build_tuned_logistic_classifier(params: dict, seed: int = 42) -> LogisticRegression:
    """Build LogisticRegression from Optuna params across scikit-learn versions.

    Search space stays expressed in penalty / C; on sklearn >= 1.10 we map
    l1 -> l1_ratio=1, l2 -> l1_ratio=0, alpha=1/C with newton-cd / lbfgs.
    """
    kwargs = {
        "max_iter": 2000,
        "random_state": seed,
        "class_weight": params.get("class_weight"),
    }
    c_val = params.get("C", 1.0)
    penalty = params.get("penalty", "l2")
    if _NEW_LOGREG_API:
        is_l1 = penalty == "l1"
        kwargs.update(
            solver="newton-cd" if is_l1 else "lbfgs",
            l1_ratio=1.0 if is_l1 else 0.0,
            alpha=1.0 / c_val,
        )
    else:
        kwargs.update(solver="liblinear", penalty=penalty, C=c_val)
    return LogisticRegression(**kwargs)


MODELS = {
    "dummy": {
        "factory": lambda seed, **p: DummyClassifier(strategy="most_frequent", **p),
        "needs_scaling": False,
    },
    "logistic": {
        "factory": lambda seed, **p: LogisticRegression(max_iter=1000, random_state=seed, **p),
        "needs_scaling": True,
    },
    "random_forest": {
        "factory": lambda seed, **p: RandomForestClassifier(
            n_estimators=p.pop("n_estimators", 50),
            n_jobs=p.pop("n_jobs", 1),
            random_state=seed,
            **p,
        ),
        "needs_scaling": False,
    },
    "decision_tree": {
        "factory": lambda seed, **p: DecisionTreeClassifier(random_state=seed, **p),
        "needs_scaling": False,
    },
}

MODEL_NAMES = ["logistic", "random_forest", "decision_tree"]


def get_model(name: str, seed: int = 42, **params):
    if name not in MODELS:
        raise ValueError(f"Unknown classification model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name]["factory"](seed, **params)


def needs_scaling(name: str) -> bool:
    if name not in MODELS:
        raise ValueError(f"Unknown classification model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name]["needs_scaling"]
