"""Model registry for Task A.

Add a new model by adding ONE entry to MODELS. Everything else (pipeline, CV, results
table, CLI) works automatically.
    needs_scaling: True for distance/gradient based models, False for trees.
"""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge


def _xgboost(seed, **params):
    from xgboost import XGBRegressor  # imported lazily: only needed if requested
    return XGBRegressor(random_state=seed, n_jobs=-1, **params)


MODELS = {
    "dummy": {"factory": lambda seed, **p: DummyRegressor(strategy="mean", **p), "needs_scaling": False},
    "linear": {"factory": lambda seed, **p: LinearRegression(**p), "needs_scaling": True},
    "ridge": {"factory": lambda seed, **p: Ridge(random_state=seed, **p), "needs_scaling": True},
    "random_forest": {
        "factory": lambda seed, **p: RandomForestRegressor(random_state=seed, n_jobs=-1, **p),
        "needs_scaling": False,
    },
    "xgboost": {"factory": _xgboost, "needs_scaling": False},
}


def get_model(name: str, seed: int = 42, **params):
    if name not in MODELS:
        raise ValueError(f"Unknown regression model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name]["factory"](seed, **params)


def needs_scaling(name: str) -> bool:
    return MODELS[name]["needs_scaling"]
