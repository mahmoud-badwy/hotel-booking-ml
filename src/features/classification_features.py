"""Feature definitions and stateless row-wise engineering for Task B (classification).

Prediction point: the moment the booking is created in the PMS, before any
amendment, cancellation, or check-in. Only information known at booking
creation may be used. Everything here is stateless, so running it inside the
Pipeline guarantees identical behavior during CV and inference without leakage.
"""
import numpy as np
import pandas as pd

from src.utils.config import load_yaml
# Single source of truth: the yaml is read once here, and every other file imports these constants.
_CLS_CFG = load_yaml("configs/classification.yaml")

TARGET = _CLS_CFG["target"]
FORBIDDEN = list(_CLS_CFG["forbidden"])

SKEWED_NUMERIC = list(_CLS_CFG["features"]["skewed_numeric"])
NUMERIC = list(_CLS_CFG["features"]["numeric"])
CATEGORICAL = list(_CLS_CFG["features"]["categorical"])

ENGINEERED = ["HasCompany"]

RAW_INPUT_COLUMNS = list(_CLS_CFG["input_columns"])
FEATURES = SKEWED_NUMERIC + NUMERIC + CATEGORICAL

# Safety net: a model feature can never appear on any blacklist.
assert not set(FEATURES) & set(FORBIDDEN + [TARGET, "Company"])

# The raw data stores missing values as the string "NULL", which pandas does not treat as NaN.
def _is_missing_marker(value) -> bool:
    if value is None or pd.isna(value):
        return True
    return str(value).strip().upper() in ("", "NULL", "NAN", "NONE")

# 9, 9.0, "9" and "9.0" must be the same agent, otherwise one-hot creates duplicate categories.
# A missing agent becomes "NoAgent", which is a meaningful category (booked without an agent).
def _clean_text(value):
    if _is_missing_marker(value):
        return np.nan
    return str(value).strip()


def _clean_agent(value) -> str:
    if _is_missing_marker(value):
        return "NoAgent"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return str(int(value)) if float(value).is_integer() else str(value)
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def add_classification_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply stateless cleaning/engineering and return only the whitelisted FEATURES."""
    out = df.copy()

    if "Company" in out.columns:
        out["HasCompany"] = (~out["Company"].map(_is_missing_marker)).astype(int)
    elif "HasCompany" in out.columns:
        out["HasCompany"] = pd.to_numeric(out["HasCompany"], errors="raise").astype(int)
    else:
        raise ValueError("Input must include 'Company' or 'HasCompany'.")

    out["Agent"] = out["Agent"].map(_clean_agent)
    for col in CATEGORICAL:
        if col != "Agent":
            out[col] = out[col].map(_clean_text)

    for col in SKEWED_NUMERIC + [c for c in NUMERIC if c != "HasCompany"]:
        out[col] = pd.to_numeric(out[col], errors="raise") # errors="raise": bad data must crash loudly instead of silently becoming NaN.

    return out[FEATURES].copy()
