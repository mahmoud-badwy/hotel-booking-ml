import numpy as np
import pandas as pd
import pytest

from src.utils.config import load_regression_config


@pytest.fixture(scope="session")
def reg_cfg():
    return load_regression_config()


@pytest.fixture()
def raw_df():
    """Small synthetic 'booking form' table with the awkward cases of the real data."""
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({
        "LeadTime": rng.integers(0, 400, n),
        "ArrivalDateYear": rng.choice([2015, 2016, 2017], n),
        "ArrivalDateMonth": rng.choice(["January", "July", "August"], n),
        "ArrivalDateDayOfMonth": rng.integers(1, 28, n),
        "StaysInWeekendNights": rng.integers(0, 3, n),
        "StaysInWeekNights": rng.integers(0, 5, n),
        "Adults": rng.integers(1, 4, n),
        "Children": rng.choice([0.0, 1.0, 2.0], n),
        "Babies": rng.integers(0, 2, n),
        "Meal": rng.choice(["BB", "HB", "SC"], n),
        "Country": rng.choice(["PRT", "FRA", "GBR", "DEU"], n),
        "MarketSegment": rng.choice(["Online TA", "Groups", "Direct"], n),
        "DistributionChannel": rng.choice(["TA/TO", "Direct"], n),
        "IsRepeatedGuest": rng.integers(0, 2, n),
        "PreviousCancellations": rng.integers(0, 3, n),
        "PreviousBookingsNotCanceled": rng.integers(0, 5, n),
        "ReservedRoomType": rng.choice(["A", "D", "E"], n),
        "DepositType": rng.choice(["No Deposit", "Non Refund"], n),
        "Agent": rng.choice(["9", "6", None], n),
        "Company": rng.choice([None, None, "40"], n),
        "CustomerType": rng.choice(["Transient", "Contract"], n),
    })
    df.loc[0, "Children"] = np.nan
    df.loc[1, "Country"] = None
    return df


@pytest.fixture()
def y_synth(raw_df):
    rng = np.random.default_rng(1)
    base = 60 + 0.3 * raw_df["Adults"] * 20 + (raw_df["ReservedRoomType"] == "E") * 40
    return pd.Series(base + rng.normal(0, 5, len(raw_df)), name="ADR")
