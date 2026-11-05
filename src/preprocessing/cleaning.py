import numpy as np
import pandas as pd


def standardize_text(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from text columns and turn 'NULL' into NaN."""
    df = df.copy()
    for col in df.select_dtypes(exclude="number").columns:
        s = df[col].astype("object")
        s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
        df[col] = s.where(s != "NULL", np.nan)
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Children->0, Country->Unknown, Agent->No_Agent, Company->HasCompany flag."""
    df = df.copy()
    df["Children"] = df["Children"].fillna(0).astype(int)
    df["Country"] = df["Country"].fillna("Unknown")
    df["Agent"] = df["Agent"].fillna("No_Agent")
    df["HasCompany"] = df["Company"].notna().astype(int)
    df = df.drop(columns=["Company"])
    return df


def remove_invalid_rows(df: pd.DataFrame, adr_max: float = 1000) -> pd.DataFrame:
    """Remove zero-guest bookings and ADR outliers."""
    df = df.copy()
    total_guests = df["Adults"] + df["Children"] + df["Babies"]
    valid_mask = (total_guests > 0) & (df["ADR"] >= 0) & (df["ADR"] <= adr_max)
    return df.loc[valid_mask].copy()


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows and reset the index."""
    return df.drop_duplicates().reset_index(drop=True)