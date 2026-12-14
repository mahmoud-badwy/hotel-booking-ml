import json
import hashlib
from pathlib import Path

from src.utils.config import resolve


def folder(cfg):
    path = resolve(cfg["paths"]["outputs_dir"]) / "classification" / "reviewed_m2"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def code_hash():
    src = Path(__file__).resolve().parents[1]
    files = list((src / "classification").rglob("*.py"))
    files.append(src / "features/classification_features.py")
    files.append(src / "preprocessing/classification_preprocessing.py")
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(src).as_posix().encode())
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()
