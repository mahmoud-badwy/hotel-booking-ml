"""Save fitted pipelines (+ metadata) so inference can load them without retraining."""
import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.utils.config import load_config, resolve


def artifact_dir(task: str, cfg=None, base_dir=None):
    cfg = cfg or load_config()
    base = resolve(base_dir or cfg["paths"]["artifacts_dir"])
    path = base / task
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_artifact(obj, task: str, name: str, metadata=None, cfg=None, base_dir=None):
    """Writes artifacts/<task>/<name>.joblib and <name>.meta.json. Returns the model path."""
    folder = artifact_dir(task, cfg, base_dir)
    model_path = folder / f"{name}.joblib"
    joblib.dump(obj, model_path)

    meta = {
        "name": name,
        "task": task,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    meta.update(metadata or {})
    (folder / f"{name}.meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return model_path
