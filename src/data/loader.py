from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

EXPECTED_SHAPE = (79330, 31)


def load_raw_data(path) -> pd.DataFrame:
    """Load H2.csv and verify it matches the expected City Hotel schema."""
    df = pd.read_csv(Path(path))
    if df.shape != EXPECTED_SHAPE:
        raise ValueError(f"Unexpected shape {df.shape}, expected {EXPECTED_SHAPE}")
    return df


def split_train_test(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42):
    """Stratified (by IsCanceled) train/test split. Returns (train_df, test_df)."""
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=test_size,
        stratify=df["IsCanceled"],
        random_state=random_state,
    )
    return df.loc[train_idx].copy(), df.loc[test_idx].copy()