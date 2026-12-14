from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features.classification_features import calendar_features
from src.preprocessing.classification_preprocessing import build_classification_preprocessor


def pipeline(model):
    return Pipeline([
        ("features", FunctionTransformer(calendar_features)),
        ("preprocessor", build_classification_preprocessor()),
        ("reduction", "passthrough"),
        ("model", model),
    ])
