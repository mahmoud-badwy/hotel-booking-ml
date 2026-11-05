import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.classification.feature_sets import TARGETS, get_feature_columns


def make_xy(df: pd.DataFrame, task: str):
    """Select the feature columns and the target for a task."""
    numeric, categorical = get_feature_columns(task)
    X = df[numeric + categorical].copy()
    y = df[TARGETS[task]].copy()
    return X, y


def build_preprocessor(task: str) -> ColumnTransformer:
    """Unfitted preprocessing pipeline: impute + scale numeric, impute + one-hot categorical."""
    numeric, categorical = get_feature_columns(task)

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=0.01,
            sparse_output=False,
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor
