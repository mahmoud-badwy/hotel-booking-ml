from src.data.loader import load_clean_data
from src.data.split import get_splits
from src.features.classification_features import TARGET, clean_booking_data
from src.utils.config import load_config

def load_classification_data(part="dev", policy="P1"):
    config = load_config()
    data = load_clean_data(config)
    development_indices, test_indices = get_splits(config, data)
    if part not in ("dev", "test"):
        raise ValueError("part must be dev or test")
    selected = data.iloc[development_indices if part == "dev" else test_indices]
    return clean_booking_data(selected, policy), selected[TARGET].astype(int)
