"""Row-wise (stateless) feature engineering for Task A.

Nothing here learns anything from data, so it cannot leak. It is the first step of the
pipeline, which means the saved model applies the exact same steps at inference time.
"""
import numpy as np
import pandas as pd

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
}

# raw categorical columns normalised to clean strings ("Unknown" when missing)
CATEGORICAL_RAW = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "CustomerType", "DepositType", "Agent",
]

ENGINEERED = [
    "total_nights", "total_guests", "has_children", "has_agent",
    "has_company", "is_domestic", "arrival_weekday",
]


def _norm_cat(v) -> str:
    """Normalise one categorical value: NaN / 'NULL' / '' -> 'Unknown', 6.0 -> '6'."""
    if v is None or pd.isna(v):
        return "Unknown"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return str(int(v)) if float(v).is_integer() else str(v)
    s = str(v).strip()
    return "Unknown" if s.upper() in ("NULL", "") else s


def _is_missing(series: pd.Series) -> pd.Series:
    return series.map(_norm_cat) == "Unknown"


def add_regression_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the engineered columns added and categoricals cleaned."""
    out = df.copy()

    children = out["Children"].fillna(0)
    out["total_nights"] = out["StaysInWeekendNights"] + out["StaysInWeekNights"]
    out["total_guests"] = out["Adults"] + children + out["Babies"]
    out["has_children"] = ((children + out["Babies"]) > 0).astype(int)

    # computed BEFORE the categorical clean-up so "missing" is still visible
    out["has_agent"] = (~_is_missing(out["Agent"])).astype(int)
    out["has_company"] = (~_is_missing(out["Company"])).astype(int)
    out["is_domestic"] = (out["Country"].map(_norm_cat) == "PRT").astype(int)

    month_num = out["ArrivalDateMonth"].map(lambda m: MONTHS.get(_norm_cat(m)))
    dates = pd.to_datetime(
        {"year": out["ArrivalDateYear"], "month": month_num, "day": out["ArrivalDateDayOfMonth"]},
        errors="coerce",
    )
    out["arrival_weekday"] = dates.dt.day_name().fillna("Unknown")

    for col in CATEGORICAL_RAW:
        out[col] = out[col].map(_norm_cat)
    return out
