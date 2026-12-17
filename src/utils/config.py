"""Config helpers. All paths in the YAML files are relative to the project root."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve(path) -> Path:
    """Turn a project-relative path into an absolute path."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_yaml(relative_path) -> dict:
    with open(resolve(relative_path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config() -> dict:
    """Shared project config (seed, paths, split, CV)."""
    return load_yaml("config.yaml")


def load_regression_config() -> dict:
    """Task A config (features, cleaning rules, ablation switches)."""
    return load_yaml("configs/regression.yaml")


def load_tuning_config() -> dict:
    """Hyperparameter tuning config (search spaces and optimizer settings)."""
    return load_yaml("configs/tuning.yaml")
