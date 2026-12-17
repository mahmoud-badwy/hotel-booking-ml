"""Inference helper for Task A (Regression): loads saved pipeline artifacts without retraining."""
import pandas as pd

from src.artifacts.loader import load_artifact


def predict_adr(booking: dict | pd.DataFrame, model_name: str = "final_model", cfg=None) -> tuple[list[float], dict]:
    """Predict ADR (euros/night) for one booking dict or a DataFrame of bookings."""
    pipe, meta = load_artifact("regression", model_name, cfg=cfg)
    if isinstance(booking, dict):
        df = pd.DataFrame([booking])
    else:
        df = booking.copy()

    required_cols = meta.get("input_columns")
    if required_cols:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input columns for ADR prediction: {missing}")
        df = df[required_cols]

    preds = [float(p) for p in pipe.predict(df)]
    return preds, meta
