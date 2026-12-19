import numpy as np
import pandas as pd

TARGET = "IsCanceled"
P1 = ["LeadTime", "ArrivalDateMonth", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled", "ReservedRoomType", "CustomerType", "Agent"]
POLICIES = {"P1": P1, "P2": P1 + ["DepositType"], "P3": P1 + ["Country"]}
EXCLUDED = ["IsCanceled", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType", "BookingChanges", "DaysInWaitingList", "ADR", "ArrivalDateYear", "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "Company"]
NUMERIC = ["LeadTime", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled"]

def strip_text(value):
    if isinstance(value, str):
        return value.strip()
    return value

def clean_agent(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text == "" or text.upper() == "NULL":
        return np.nan
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text

def clean_booking_data(frame, policy="P1"):
    if policy not in POLICIES:
        raise ValueError(f"Unknown feature policy: {policy}")
    cleaned = frame.copy()
    for name in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[name] = cleaned[name].map(strip_text)
    if "Agent" in cleaned:
        cleaned["Agent"] = cleaned["Agent"].map(clean_agent)
    for name in POLICIES[policy]:
        if name not in cleaned:
            cleaned[name] = np.nan
    return cleaned[POLICIES[policy]].copy()

