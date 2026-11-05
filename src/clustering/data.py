"""H2 loading, schema checks, and deterministic feature construction."""
import pandas as pd
import numpy as np
from src.data.loader import load_raw
from src.utils.config import load_config

URL = 'https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv'
COLUMNS = 'IsCanceled LeadTime ArrivalDateYear ArrivalDateMonth ArrivalDateWeekNumber ArrivalDateDayOfMonth StaysInWeekendNights StaysInWeekNights Adults Children Babies Meal Country MarketSegment DistributionChannel IsRepeatedGuest PreviousCancellations PreviousBookingsNotCanceled ReservedRoomType AssignedRoomType BookingChanges DepositType Agent Company DaysInWaitingList CustomerType ADR RequiredCarParkingSpaces TotalOfSpecialRequests ReservationStatus ReservationStatusDate'.split()
NUMERIC = ['LeadTime', 'TotalNights', 'Adults', 'Children', 'Babies']
CATEGORICAL = ['Meal', 'MarketSegment', 'CustomerType', 'ReservedRoomType']
SOURCE_FEATURES = ['LeadTime', 'StaysInWeekendNights', 'StaysInWeekNights', 'Adults', 'Children', 'Babies'] + CATEGORICAL

def load_data(cfg=None):
    """Read shared raw H2 data, retaining duplicate rows for descriptive fitting."""
    df = load_raw(cfg or load_config())
    if len(df) != 79330 or set(df.columns) != set(COLUMNS):
        raise ValueError('Expected original H2: 79,330 rows and the exact 31 source columns.')
    for column in df.select_dtypes(include=['object', 'string']):
        df[column] = df[column].str.strip().replace({'NULL': np.nan, '': np.nan})
    return df

def make_features(df):
    # Explicit allowlist: outcome columns never enter the model.
    x = df[SOURCE_FEATURES].copy()
    for col in SOURCE_FEATURES[:6]:
        x[col] = pd.to_numeric(x[col], errors='raise')
        if not np.isfinite(x[col].dropna()).all() or (x[col].dropna() % 1 != 0).any():
            raise ValueError(f'Non-finite or fractional count/duration in {col}')
        if x[col].notna().sum() == 0:
            raise ValueError(f'Entirely missing model input: {col}')
        if (x[col].dropna() < 0).any():
            raise ValueError(f'Negative count/duration in {col}; review input before modeling.')
    x['TotalNights'] = x['StaysInWeekendNights'] + x['StaysInWeekNights']
    # Paper identifies Undefined and SC as no meal package.
    x['Meal'] = x['Meal'].replace({'Undefined': 'SC'})
    return x[NUMERIC + CATEGORICAL]
