"""Task A (Regression) pipeline: model registry (3 families), preprocessing, PCA, and inference."""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.artifacts.loader import load_artifact
from src.preprocessing.regression_preprocessing import build_regression_preprocessor


def _xgboost(seed, **params):
    from xgboost import XGBRegressor
    defaults = {"random_state": seed, "n_jobs": -1}
    defaults.update(params)
    return XGBRegressor(**defaults)


def _random_forest(seed, **params):
    defaults = {"random_state": seed, "n_jobs": -1}
    defaults.update(params)
    return RandomForestRegressor(**defaults)


MODELS = {
    "ridge": {"factory": lambda seed, **p: Ridge(random_state=seed, **p), "needs_scaling": True},
    "random_forest": {"factory": _random_forest, "needs_scaling": False},
    "xgboost": {"factory": _xgboost, "needs_scaling": False},
}


def get_model(name: str, seed: int = 42, **params):
    if name not in MODELS:
        raise ValueError(f"Unknown regression model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name]["factory"](seed, **params)


def needs_scaling(name: str) -> bool:
    return MODELS[name]["needs_scaling"]


def build_regression_pipeline(model_name, reg_cfg, seed=42, params=None, log_target=None):
    """Build complete Task A pipeline: feature engineering -> preprocessing -> model."""
    params = params or {}
    if log_target is None:
        log_target = reg_cfg["preprocessing"].get("log_target", False)

    pipe = Pipeline(
        [
            ("preprocessor", build_regression_preprocessor(reg_cfg, scale=needs_scaling(model_name))),
            ("model", get_model(model_name, seed=seed, **params)),
        ]
    )
    if log_target:
        pipe = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def build_pca_regression_pipeline(
    model_name: str,
    reg_cfg: dict,
    n_components: float | int = 0.95,
    seed: int = 42,
    params: dict | None = None,
) -> Pipeline:
    """Preprocessor (scaled) -> PCA -> Regressor (fitted strictly inside each CV fold)."""
    params = params or {}
    return Pipeline(
        [
            ("preprocessor", build_regression_preprocessor(reg_cfg, scale=True)),
            ("pca", PCA(n_components=n_components, random_state=seed)),
            ("model", get_model(model_name, seed=seed, **params)),
        ]
    )


def predict_adr(booking: dict | pd.DataFrame, model_name: str = "final_model", cfg=None) -> tuple[list[float], dict]:
    """Predict ADR (EUR/night) using a saved regression artifact without retraining."""
    pipe, meta = load_artifact("regression", model_name, cfg=cfg)
    df = pd.DataFrame([booking]) if isinstance(booking, dict) else booking.copy()

    required_cols = meta.get("input_columns")
    if required_cols:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input columns for ADR prediction: {missing}")
        df = df[required_cols]

    preds = [float(p) for p in pipe.predict(df)]
    return preds, meta
