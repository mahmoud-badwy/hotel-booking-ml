"""Standalone H2 ingestion and clustering feature construction.

No supervised split, target, or task-specific preprocessing is imported here.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve

SOURCE_COLUMNS = (
    "IsCanceled LeadTime ArrivalDateYear ArrivalDateMonth ArrivalDateWeekNumber "
    "ArrivalDateDayOfMonth StaysInWeekendNights StaysInWeekNights Adults Children "
    "Babies Meal Country MarketSegment DistributionChannel IsRepeatedGuest "
    "PreviousCancellations PreviousBookingsNotCanceled ReservedRoomType "
    "AssignedRoomType BookingChanges DepositType Agent Company DaysInWaitingList "
    "CustomerType ADR RequiredCarParkingSpaces TotalOfSpecialRequests "
    "ReservationStatus ReservationStatusDate"
).split()
NUMERIC = ["LeadTime", "TotalNights", "Adults", "Children", "Babies"]
CATEGORICAL = ["Meal", "MarketSegment", "CustomerType", "ReservedRoomType"]
INPUT_COLUMNS = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
                 "Adults", "Children", "Babies", *CATEGORICAL]


def load_h2(path: str | Path | None = None) -> pd.DataFrame:
    """Load the original City Hotel file and retain one row per published record."""
    source = resolve(path or load_config()["paths"]["raw_data"])
    frame = pd.read_csv(source)
    if frame.shape != (79_330, 31) or set(frame.columns) != set(SOURCE_COLUMNS):
        raise ValueError("Clustering requires original H2.csv (79,330 rows, 31 source columns)")
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        frame[column] = frame[column].str.strip().replace({"NULL": np.nan, "": np.nan})
    return frame.reset_index(drop=True)


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Allowlist booking attributes and derive a single stay-duration field."""
    missing = set(INPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing clustering inputs: {sorted(missing)}")
    features = frame[INPUT_COLUMNS].copy()
    for column in INPUT_COLUMNS[:6]:
        values = pd.to_numeric(features[column], errors="raise")
        nonmissing = values.dropna()
        if nonmissing.empty or not np.isfinite(nonmissing).all():
            raise ValueError(f"Invalid numeric input: {column}")
        if (nonmissing < 0).any() or (nonmissing % 1 != 0).any():
            raise ValueError(f"Negative or fractional count in {column}")
        features[column] = values
    features["TotalNights"] = (features["StaysInWeekendNights"]
                                + features["StaysInWeekNights"])
    features["Meal"] = features["Meal"].replace({"Undefined": "SC"})
    for column in CATEGORICAL:
        features[column] = features[column].astype("string").str.strip()
    return features[NUMERIC + CATEGORICAL]


def audit(frame: pd.DataFrame, features: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return source-column statistics and a compact data-quality summary."""
    table = pd.DataFrame({"dtype": frame.dtypes.astype(str),
                          "missing": frame.isna().sum(),
                          "unique_nonmissing": frame.nunique(dropna=True)})
    quality = {"source_rows": int(len(frame)), "source_columns": int(frame.shape[1]),
               "duplicate_rows_retained": int(frame.duplicated().sum()),
               "missing_children": int(frame["Children"].isna().sum()),
               "zero_night_bookings": int(features["TotalNights"].eq(0).sum()),
               "zero_known_guests": int(frame[["Adults", "Children", "Babies"]]
                                        .sum(axis=1, min_count=3).eq(0).sum()),
               "rows_removed": 0}
    return table, quality
