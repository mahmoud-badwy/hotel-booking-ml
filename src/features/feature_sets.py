"""Feature sets per task. Prediction point: the moment the booking enters the PMS."""

TARGETS = {"classification": "IsCanceled", "regression": "ADR"}

# Directly encode the outcome of the booking
LEAKAGE_DIRECT = ["ReservationStatus", "ReservationStatusDate"]

# Only known later in the booking lifecycle
POST_BOOKING = ["AssignedRoomType", "BookingChanges", "DaysInWaitingList"]

# May be added after the booking was made (excluded by default, planned ablation)
BORDERLINE = ["RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
USE_BORDERLINE = False

BASE_NUMERIC = [
    "LeadTime", "LeadTimeLog", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "TotalNights", "Adults", "Children", "Babies", "TotalGuests",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "HasCompany",
]
BASE_CATEGORICAL = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType",
]


def get_feature_columns(task: str, use_borderline: bool = USE_BORDERLINE):
    """Return (numeric_columns, categorical_columns) for 'classification' or 'regression'."""
    numeric = list(BASE_NUMERIC)
    categorical = list(BASE_CATEGORICAL)
    if task == "classification":
        numeric.append("ADR")          # the rate is quoted at booking time
    if use_borderline:
        numeric += BORDERLINE
    return numeric, categorical