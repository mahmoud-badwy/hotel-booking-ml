import json
from pathlib import Path
import joblib
import pandas as pd
from src.features.classification_features import P1, clean_booking_data
from src.utils.config import resolve

FORBIDDEN_INPUTS = {"IsCanceled", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType", "BookingChanges", "DaysInWaitingList", "ADR", "ArrivalDateYear", "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "Company", "DepositType", "Country"}

def predict_cancellation(booking: dict) -> dict:
    artifact = resolve("artifacts/classification/best_pipeline.joblib")
    metadata_file = resolve("artifacts/classification/metadata.json")
    if not artifact.exists() or not metadata_file.exists():
        raise FileNotFoundError("Classification artifact missing. Run: python main.py train --task classification --model all")
    forbidden = set(booking) & FORBIDDEN_INPUTS
    if forbidden:
        raise ValueError(f"Excluded classification fields provided: {sorted(forbidden)}")
    frame = clean_booking_data(pd.DataFrame([booking]), "P1")
    model = joblib.load(artifact)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    probability = float(model.predict_proba(frame)[0, 1])
    prediction = int(model.predict(frame)[0])
    return {"IsCanceled": prediction, "label": "Canceled" if prediction else "Not canceled",
            "cancellation_probability": probability, "model": metadata["selected_model"]}

def predict(booking, model_name="best_pipeline", cfg=None):
    return predict_cancellation(booking)
