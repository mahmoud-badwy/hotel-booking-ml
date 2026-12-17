"""Preprocessing pipeline for Task B (classification)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features.classification_features import (
    CATEGORICAL,
    ENGINEERED,
    LEAKAGE_DROP,
    NUMERIC,
    RAW_INPUT_COLUMNS,
    SKEWED_NUMERIC,
    TARGET,
    TIMING_DROP,
    add_classification_features,
)


def resolve_features(cls_cfg: dict | None = None) -> dict:
    """Validate feature configuration and run the leakage guard."""
    if cls_cfg is None:
        input_columns = list(RAW_INPUT_COLUMNS)
        skewed_numeric = list(SKEWED_NUMERIC)
        numeric = list(NUMERIC)
        categorical = list(CATEGORICAL)
        forbidden = set(LEAKAGE_DROP + TIMING_DROP + [TARGET])
    else:
        feats = cls_cfg["features"]
        input_columns = list(cls_cfg["input_columns"])
        skewed_numeric = list(feats["skewed_numeric"])
        numeric = list(feats["numeric"])
        categorical = list(feats["categorical"])
        forbidden = set(cls_cfg.get("forbidden", LEAKAGE_DROP + TIMING_DROP + [TARGET]))

    all_features = skewed_numeric + numeric + categorical
    bad = forbidden & (set(all_features) | set(input_columns))
    if bad:
        raise ValueError(f"Forbidden (leakage-prone) columns used for classification: {sorted(bad)}")

    unknown = set(all_features) - set(input_columns) - set(ENGINEERED)
    if unknown:
        raise ValueError(f"Features neither in input_columns nor engineered: {sorted(unknown)}")

    return {
        "input_columns": input_columns,
        "skewed_numeric": skewed_numeric,
        "numeric": numeric,
        "categorical": categorical,
    }


def build_classification_column_transformer(cls_cfg: dict | None = None, scale: bool = True) -> ColumnTransformer:
    """ColumnTransformer fitted on training data only (impute -> log1p -> scale -> one-hot)."""
    f = resolve_features(cls_cfg)
    min_frequency = cls_cfg["preprocessing"]["min_frequency"] if cls_cfg else 0.01

    skewed_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ]
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        skewed_steps.append(("scaler", StandardScaler()))
        numeric_steps.append(("scaler", StandardScaler()))

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=min_frequency,
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer(
        [
            ("skewed", Pipeline(skewed_steps), f["skewed_numeric"]),
            ("num", Pipeline(numeric_steps), f["numeric"]),
            ("cat", categorical, f["categorical"]),
        ],
        remainder="drop",
    )


def build_classification_preprocessor(cls_cfg: dict | None = None, scale: bool = True) -> Pipeline:
    """engineer features -> impute -> log1p (skewed) -> scale -> one-hot.

    All stateful steps (medians, scaler statistics, infrequent category thresholds)
    are fitted on training data only when the pipeline is fitted.
    """
    return Pipeline([
        ("features", FunctionTransformer(add_classification_features, validate=False)),
        ("columns", build_classification_column_transformer(cls_cfg, scale=scale)),
    ])
