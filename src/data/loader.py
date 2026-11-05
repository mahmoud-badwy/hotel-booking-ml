"""TEMPORARY shared data layer (the data/EDA member owns the final version).

Contract used by every task:
    load_clean_data() -> DataFrame with stripped strings and "NULL" turned into NaN.
"""
import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype

from src.utils.config import load_config, resolve


def load_raw(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    return pd.read_csv(resolve(cfg["paths"]["raw_data"]))


def load_clean_data(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df = load_raw(cfg)

    # 1) H2 pads many text columns with trailing spaces ("BB       ") -> strip them
    for col in df.columns:
        if is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].str.strip()

    # 2) Agent / Company store missing values as the STRING "NULL" -> real NaN
    for col in ("Agent", "Company"):
        df[col] = df[col].replace("NULL", np.nan)

    # 3) Optional exact-duplicate removal (decision pending in the team)
    if cfg["data"]["drop_duplicates"]:
        df = df.drop_duplicates()

    # stable positional index so saved splits stay valid
    return df.reset_index(drop=True)
