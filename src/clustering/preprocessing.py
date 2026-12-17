"""Clustering-only transformations fitted without supervised outcomes."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.clustering.data import CATEGORICAL, NUMERIC


def clip_standardized(values):
    """Bound rare extreme counts after scaling so they do not dominate distance."""
    return np.clip(values, -3.0, 3.0)


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
        ("clip", FunctionTransformer(clip_standardized, feature_names_out="one-to-one")),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("numeric", numeric, NUMERIC),
                              ("categorical", categorical, CATEGORICAL)],
                             remainder="drop", verbose_feature_names_out=True)
