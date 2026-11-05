"""One saved train/test split shared by ALL supervised tasks.

dev  = used for baselines, cross-validation and tuning
test = locked until the final evaluation
"""
import json

import numpy as np
from sklearn.model_selection import train_test_split

from src.data.loader import load_clean_data
from src.utils.config import load_config, resolve


def get_splits(cfg=None, df=None):
    """Return (dev_idx, test_idx) as positional indices of load_clean_data()."""
    cfg = cfg or load_config()
    seed = cfg["project"]["seed"]
    test_size = cfg["split"]["test_size"]
    dedup = int(cfg["data"]["drop_duplicates"])

    name = f"split_seed{seed}_test{int(test_size * 100)}_dedup{dedup}.json"
    path = resolve(cfg["paths"]["splits_dir"]) / name

    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return np.array(saved["dev_idx"]), np.array(saved["test_idx"])

    if df is None:
        df = load_clean_data(cfg)
    idx = np.arange(len(df))
    dev_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        random_state=seed,
        stratify=df[cfg["split"]["stratify_on"]],
    )
    dev_idx, test_idx = np.sort(dev_idx), np.sort(test_idx)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dev_idx": dev_idx.tolist(), "test_idx": test_idx.tolist()}), encoding="utf-8")
    return dev_idx, test_idx
