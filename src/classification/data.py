"""Classification data access: cleaning rules + shared dev/test separation."""
import pandas as pd

from src.data.loader import load_clean_data
from src.data.split import get_splits
from src.features.classification_features import TARGET
from src.preprocessing.classification_preprocessing import resolve_features
from src.utils.config import load_config, load_yaml


def load_classification_config() -> dict:
    """Task B config (features, cleaning rules, baseline models, tuning spaces)."""
    return load_yaml("configs/classification.yaml")


def clean_classification_rows(df: pd.DataFrame, cls_cfg: dict | None = None):
    """Rule-based row validity for classification (no statistics learned -> safe on dev & test).

    Drops rows with invalid targets, zero guests, or zero nights.
    Does NOT filter by ADR (ADR is a regression concern, not a classification input).
    Preserves the original index from load_clean_data().
    """
    rules = (cls_cfg or {}).get("cleaning", {})
    min_guests = rules.get("min_guests", 1)
    min_nights = rules.get("min_nights", 1)
    target = (cls_cfg or {}).get("target", TARGET)

    n0 = len(df)
    valid_target = df[target].isin([0, 1]) if target in df.columns else pd.Series(True, index=df.index)
    guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]

    bad_guests = guests < min_guests
    bad_nights = nights < min_nights
    keep = valid_target & ~bad_guests & ~bad_nights

    report = {
        "rows_before": n0,
        "dropped_invalid_target": int((~valid_target).sum()),
        "dropped_zero_guests": int((valid_target & bad_guests).sum()),
        "dropped_zero_nights": int((valid_target & ~bad_guests & bad_nights).sum()),
        "rows_after": int(keep.sum()),
    }
    return df[keep].copy(), report


def load_classification_frame(part: str = "dev", allow_test: bool = False, cfg=None, cls_cfg=None):
    """Load full cleaned DataFrame for one partition (used by EDA)."""
    if part == "test" and not allow_test:
        raise PermissionError(
            "The test set is locked. Use it ONCE for the final evaluation (allow_test=True)."
        )
    if part not in ("dev", "test"):
        raise ValueError(f"part must be 'dev' or 'test', got '{part}'")

    cfg = cfg or load_config()
    cls_cfg = cls_cfg or load_classification_config()

    df = load_clean_data(cfg)
    dev_idx, test_idx = get_splits(cfg, df)
    subset = df.iloc[dev_idx if part == "dev" else test_idx]
    return clean_classification_rows(subset, cls_cfg)


def load_classification_data(part: str = "dev", allow_test: bool = False, cfg=None, cls_cfg=None):
    """Return (X, y, report). X contains only allowed booking-creation columns."""
    cls_cfg = cls_cfg or load_classification_config()
    df, report = load_classification_frame(part=part, allow_test=allow_test, cfg=cfg, cls_cfg=cls_cfg)

    columns = resolve_features(cls_cfg)["input_columns"]
    target = cls_cfg.get("target", TARGET)
    X = df[columns].copy()
    y = df[target].astype(int).copy()
    return X, y, report
