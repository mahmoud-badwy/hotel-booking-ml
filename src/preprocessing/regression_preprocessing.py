"""Preprocessing pipeline for Task A (regression)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features.regression_features import ENGINEERED, add_regression_features


def resolve_features(reg_cfg: dict) -> dict:
    """Apply ablation switches and run the leakage guard.

    Returns dict with: input_columns, numeric_plain, numeric_log, categorical.
    """
    feats = reg_cfg["features"]
    numeric_plain = list(feats["numeric_plain"])
    numeric_log = list(feats["numeric_log"])
    categorical = list(feats["categorical"])
    input_columns = list(reg_cfg["input_columns"])
    opt = reg_cfg.get("optional_features", {})

    if opt.get("include_year"):
        numeric_plain.append("ArrivalDateYear")
    if opt.get("include_special_requests"):
        numeric_plain.append("TotalOfSpecialRequests")
        input_columns.append("TotalOfSpecialRequests")
    if opt.get("include_waiting_list"):
        numeric_log.append("DaysInWaitingList")
        input_columns.append("DaysInWaitingList")

    all_features = numeric_plain + numeric_log + categorical
    forbidden = set(reg_cfg["forbidden"])

    # --- leakage guard: fail loudly instead of silently training on a bad column ---
    bad = forbidden & (set(all_features) | set(input_columns))
    if bad:
        raise ValueError(f"Forbidden (leakage-prone) columns used for regression: {sorted(bad)}")
    unknown = set(all_features) - set(input_columns) - set(ENGINEERED)
    if unknown:
        raise ValueError(f"Features neither in input_columns nor engineered: {sorted(unknown)}")

    return {
        "input_columns": input_columns,
        "numeric_plain": numeric_plain,
        "numeric_log": numeric_log,
        "categorical": categorical,
    }


def build_regression_preprocessor(reg_cfg: dict, scale: bool = True) -> Pipeline:
    """engineer features -> impute -> log1p (skewed) -> scale -> one-hot.

    scale=True  for Linear / KNN / SVR / MLP, scale=False for tree models.
    Everything stateful is fitted on training data only when the pipeline is fitted.
    """
    f = resolve_features(reg_cfg)
    min_freq = reg_cfg["preprocessing"]["min_frequency"]

    plain_steps = [("impute", SimpleImputer(strategy="median"))]
    log_steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ]
    if scale:
        plain_steps.append(("scale", StandardScaler()))
        log_steps.append(("scale", StandardScaler()))

    columns = ColumnTransformer(
        [
            ("num_plain", Pipeline(plain_steps), f["numeric_plain"]),
            ("num_log", Pipeline(log_steps), f["numeric_log"]),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_freq,
                    sparse_output=False,
                ),
                f["categorical"],
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("engineer", FunctionTransformer(add_regression_features, validate=False)),
            ("columns", columns),
        ]
    )
