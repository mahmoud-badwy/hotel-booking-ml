"""Inference for Task B (classification) using saved artifacts without retraining."""
import pandas as pd

from src.artifacts.loader import load_artifact
from src.features.classification_features import (
    LEAKAGE_DROP,
    NUMERIC,
    RAW_INPUT_COLUMNS,
    SKEWED_NUMERIC,
    TARGET,
    TIMING_DROP,
)
from src.utils.config import load_config

FORBIDDEN_INPUTS = set(LEAKAGE_DROP + TIMING_DROP + [TARGET])
REQUIRED_COLUMNS = [c for c in RAW_INPUT_COLUMNS if c not in ("Company", "Agent")]


def _prepare_booking_frame(booking) -> pd.DataFrame:
    if isinstance(booking, dict):
        forbidden = FORBIDDEN_INPUTS & set(booking.keys())
        if forbidden:
            raise ValueError(f"Forbidden leakage columns provided: {sorted(forbidden)}")
        missing = [c for c in REQUIRED_COLUMNS if c not in booking]
        if missing:
            raise ValueError(f"Missing required booking fields: {missing}")
        row = {col: booking.get(col, None) for col in RAW_INPUT_COLUMNS}
        frame = pd.DataFrame([row], columns=RAW_INPUT_COLUMNS)
    elif isinstance(booking, pd.DataFrame):
        forbidden = FORBIDDEN_INPUTS & set(booking.columns)
        if forbidden:
            raise ValueError(f"Forbidden leakage columns provided: {sorted(forbidden)}")
        missing = [c for c in REQUIRED_COLUMNS if c not in booking.columns]
        if missing:
            raise ValueError(f"Missing required booking columns: {missing}")
        frame = booking.copy()
        for optional in ("Company", "Agent"):
            if optional not in frame.columns:
                frame[optional] = None
        frame = frame[RAW_INPUT_COLUMNS].copy()
    else:
        raise ValueError("Booking input must be a dict or pandas DataFrame.")

    for col in SKEWED_NUMERIC + [c for c in NUMERIC if c != "HasCompany"]:
        vals = pd.to_numeric(frame[col], errors="raise")
        if col != "Children" and vals.isna().any():
            raise ValueError(f"Field '{col}' cannot be missing.")
        if (vals.dropna() < 0).any():
            raise ValueError(f"Field '{col}' cannot be negative.")

    guests = frame["Adults"] + frame["Children"].fillna(0) + frame["Babies"]
    nights = frame["StaysInWeekendNights"] + frame["StaysInWeekNights"]
    if (guests <= 0).any() or (nights <= 0).any():
        raise ValueError("Booking must have at least 1 guest and 1 night.")
    if not frame["IsRepeatedGuest"].isin([0, 1]).all():
        raise ValueError("IsRepeatedGuest must be 0 or 1.")
    return frame


def predict(booking, model_name: str = "selected_model", cfg=None) -> dict:
    """Predict IsCanceled using a saved classification artifact without retraining."""
    cfg = cfg or load_config()
    frame = _prepare_booking_frame(booking)
    fitted, metadata = load_artifact("classification", model_name, cfg=cfg)
    probability = float(fitted.predict_proba(frame)[0, 1])
    return {
        "IsCanceled": int(probability > 0.5),
        "cancellation_probability": probability,
        "model": metadata.get("artifact", metadata.get("name", model_name)),
        "cv_f1": metadata.get("cv_f1"),
    }
