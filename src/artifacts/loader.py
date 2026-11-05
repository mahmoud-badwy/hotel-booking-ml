"""Load saved artifacts (used by the app / CLI predict commands)."""
import json

import joblib

from src.artifacts.saver import artifact_dir


def load_artifact(task: str, name: str, cfg=None, base_dir=None):
    """Return (fitted_object, metadata_dict)."""
    folder = artifact_dir(task, cfg, base_dir)
    model_path = folder / f"{name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Artifact not found: {model_path}\n"
            f"Regenerate it with: python main.py train --task {task} --model <model>"
        )
    meta_path = folder / f"{name}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return joblib.load(model_path), meta


def list_artifacts(task: str, cfg=None, base_dir=None):
    return sorted(p.stem for p in artifact_dir(task, cfg, base_dir).glob("*.joblib"))
