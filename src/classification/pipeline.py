from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from src.classification.models import get_model
from src.preprocessing.classification_preprocessing import build_classification_preprocessor

def build_classification_pipeline(name, seed=42, policy="P1", reduction=None):
    if reduction == "pca":
        reducer = PCA(n_components=0.95, svd_solver="full")
    elif reduction == "lda":
        reducer = LinearDiscriminantAnalysis(n_components=1, solver="svd")
    else:
        reducer = "passthrough"
    return Pipeline([("prep", build_classification_preprocessor(policy)), ("reduction", reducer), ("model", get_model(name, seed))])
