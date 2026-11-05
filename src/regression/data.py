"""Regression data access: cleaning rules + dev/test separation."""
import pandas as pd

from src.data.loader import load_clean_data
from src.data.split import get_splits
from src.preprocessing.regression_preprocessing import resolve_features
from src.utils.config import load_config, load_regression_config


def clean_regression_rows(df: pd.DataFrame, reg_cfg: dict):
    """Rule-based row validity for ADR (no statistics learned -> safe on dev AND test).

    ADR <= 0 : complimentary / invalid price, not a real nightly rate
    ADR > max: absurd outlier (the 5400 row)
    """
    rules = reg_cfg["cleaning"]
    target = reg_cfg["target"]
    n0 = len(df)
    df = df[df[target].notna()]
    n_missing = n0 - len(df)
    low = df[target] <= rules["min_adr_exclusive"]
    high = df[target] > rules["max_adr"]
    report = {
        "rows_before": n0,
        "dropped_missing_target": int(n_missing),
        "dropped_adr_le_0": int(low.sum()),
        "dropped_adr_gt_max": int(high.sum()),
    }
    df = df[~low & ~high]
    report["rows_after"] = len(df)
    return df, report


def load_regression_data(part="dev", allow_test=False, cfg=None, reg_cfg=None):
    """Return (X, y, report). X only contains the allowed 'booking form' columns.

    part='dev'  -> training/validation data (use this for everything until the end)
    part='test' -> locked; requires allow_test=True (final evaluation only)
    """
    if part == "test" and not allow_test:
        raise PermissionError(
            "The test set is locked. Use it ONCE for the final evaluation (allow_test=True)."
        )
    cfg = cfg or load_config()
    reg_cfg = reg_cfg or load_regression_config()

    df = load_clean_data(cfg)
    dev_idx, test_idx = get_splits(cfg, df)
    df = df.iloc[dev_idx if part == "dev" else test_idx]
    df, report = clean_regression_rows(df, reg_cfg)

    columns = resolve_features(reg_cfg)["input_columns"]  # also runs the leakage guard
    X = df[columns].copy()
    y = df[reg_cfg["target"]].astype(float).copy()
    return X, y, report
