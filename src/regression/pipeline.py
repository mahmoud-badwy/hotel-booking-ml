"""Build the complete Task A pipeline: preprocessing + model (+ optional log target)."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from src.preprocessing.regression_preprocessing import build_regression_preprocessor
from src.regression.models import get_model, needs_scaling


def build_regression_pipeline(model_name, reg_cfg, seed=42, params=None, log_target=None):
    """One object that goes from raw booking-form columns to a predicted ADR.

    Saving this single object guarantees inference uses identical preprocessing.
    """
    params = params or {}
    if log_target is None:
        log_target = reg_cfg["preprocessing"].get("log_target", False)

    pipe = Pipeline(
        [
            ("preprocessor", build_regression_preprocessor(reg_cfg, scale=needs_scaling(model_name))),
            ("model", get_model(model_name, seed=seed, **params)),
        ]
    )
    if log_target:  # train on log1p(ADR); predictions are converted back to euros
        pipe = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe
