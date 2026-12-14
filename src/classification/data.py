import hashlib
from pathlib import Path

import numpy as np

from src.data.loader import load_clean_data
from src.data.split import get_splits
from src.utils.config import resolve


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data(cfg):
    if file_hash(resolve(cfg["paths"]["raw_data"])) != "6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4":
        raise ValueError("Use the exact supplied H2.csv for the positional split")
    frame = load_clean_data(cfg)
    if frame.shape != (53428, 31) or not frame["IsCanceled"].isin([0, 1]).all():
        raise ValueError("Expected the supplied deduplicated H2 data: 53,428 rows and 31 columns")
    development_indices, test_indices = get_splits(cfg, frame)
    split_path = resolve(cfg["paths"]["splits_dir"]) / "split_seed42_test20_dedup1.json"
    if file_hash(split_path) != "ce992848ae1adda1b4c23a2cc396d61113a3f7eefbff60fdb8192a4809db3b89":
        raise ValueError("Shared split has changed")
    combined = np.r_[development_indices, test_indices]
    if not np.array_equal(np.sort(combined), np.arange(len(frame))):
        raise ValueError("Shared split must cover each deduplicated H2 row exactly once")
    return frame, development_indices, test_indices
