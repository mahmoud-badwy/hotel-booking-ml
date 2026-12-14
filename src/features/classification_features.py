import pandas as pd

INPUT_COLUMNS = ["BookingDate", "IsRepeatedGuest"]


def booking_dates(frame):
    arrival = pd.to_datetime(
        frame["ArrivalDateYear"].astype(str) + "-" + frame["ArrivalDateMonth"] + "-"
        + frame["ArrivalDateDayOfMonth"].astype(str), format="%Y-%B-%d", errors="raise"
    )
    lead_time = pd.to_numeric(frame["LeadTime"], errors="raise")
    if lead_time.isna().any() or (lead_time < 0).any() or (lead_time % 1 != 0).any():
        raise ValueError("LeadTime must contain nonnegative integer days")
    return arrival - pd.to_timedelta(lead_time, unit="D")


def historical_inputs(frame):
    return pd.DataFrame({"BookingDate": booking_dates(frame).dt.strftime("%Y-%m-%d"),
                         "IsRepeatedGuest": frame["IsRepeatedGuest"]}, index=frame.index)


def calendar_features(frame):
    if list(frame.columns) != INPUT_COLUMNS:
        raise ValueError("Expected BookingDate and IsRepeatedGuest, in that order")
    dates = pd.to_datetime(frame["BookingDate"], format="%Y-%m-%d", errors="raise")
    repeated = pd.to_numeric(frame["IsRepeatedGuest"], errors="raise")
    if dates.isna().any() or not repeated.isin([0, 1]).all():
        raise ValueError("BookingDate is required and IsRepeatedGuest must be 0 or 1")
    return pd.DataFrame({"BookingYear": dates.dt.year, "IsRepeatedGuest": repeated,
                         "BookingMonth": dates.dt.month.astype(str),
                         "BookingDayOfWeek": dates.dt.dayofweek.astype(str)}, index=frame.index)
