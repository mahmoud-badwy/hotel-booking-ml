from datetime import date

import pandas as pd

from src.artifacts.loader import load_artifact
from src.features.classification_features import INPUT_COLUMNS
from src.utils.config import load_config


def predict(booking, cfg=None):
    cfg = cfg or load_config()
    if not isinstance(booking, dict) or set(booking) != set(INPUT_COLUMNS):
        raise ValueError("Provide exactly BookingDate (YYYY-MM-DD) and IsRepeatedGuest (0 or 1)")
    if not isinstance(booking["BookingDate"], str):
        raise ValueError("BookingDate must use YYYY-MM-DD")
    if type(booking["IsRepeatedGuest"]) is not int or booking["IsRepeatedGuest"] not in [0, 1]:
        raise ValueError("IsRepeatedGuest must be integer 0 or 1")
    if date.fromisoformat(booking["BookingDate"]).isoformat() != booking["BookingDate"]:
        raise ValueError("Expected YYYY-MM-DD")
    inputs = pd.DataFrame([booking], columns=INPUT_COLUMNS)
    fitted, metadata = load_artifact("classification", "reviewed_selected", cfg=cfg)
    probability = float(fitted.predict_proba(inputs)[0, 1])
    return {"IsCanceled": int(probability > 0.5), "cancellation_probability": probability,
            "model": metadata["artifact"], "cv_f1": metadata["cv_f1"],
            "independent_test": metadata["independent_test"]}
