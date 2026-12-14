"""Build the complete Task B pipeline: feature engineering + preprocessing + model."""
from sklearn.pipeline import Pipeline

from src.classification.models import get_model, needs_scaling
from src.preprocessing.classification_preprocessing import build_classification_preprocessor


def build_classification_pipeline(
    model_name: str = "logistic",
    cls_cfg: dict | None = None,
    seed: int = 42,
    params: dict | None = None,
    scale: bool | None = None,
    reduction=None,
    classifier=None,
) -> Pipeline:
    """One object going from raw booking-form columns to predicted cancellation.

    Saving this single object guarantees inference uses identical preprocessing.
    """
    if classifier is None:
        classifier = get_model(model_name, seed=seed, **(params or {}))
    use_scale = needs_scaling(model_name) if scale is None else scale

    return Pipeline([
        ("preprocessor", build_classification_preprocessor(cls_cfg, scale=use_scale)),
        ("reduction", reduction if reduction is not None else "passthrough"),
        ("model", classifier),
    ])
