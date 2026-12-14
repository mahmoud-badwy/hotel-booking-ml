"""Exploratory data analysis on the cleaned classification DEV partition."""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loader import load_clean_data, load_raw
from src.data.split import get_splits
from src.utils.config import load_config, resolve
from .data import load_classification_config, load_classification_frame


def analyze(cfg=None, cls_cfg=None) -> dict:
    """Summarize cleaned classification DEV data (never touches the held-out test set)."""
    cfg = cfg or load_config()
    cls_cfg = cls_cfg or load_classification_config()
    raw_data = load_raw(cfg)
    clean_data = load_clean_data(cfg)
    dev_idx, _ = get_splits(cfg, clean_data)
    dev_before_rules = clean_data.iloc[dev_idx]
    development, clean_report = load_classification_frame("dev", cfg=cfg, cls_cfg=cls_cfg)

    output = resolve(cfg["paths"]["outputs_dir"]) / "classification" / "eda"
    output.mkdir(parents=True, exist_ok=True)

    categorical_cols = [
        "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
        "ReservedRoomType", "AssignedRoomType", "DepositType", "Agent", "Company",
        "CustomerType", "ReservationStatus", "ReservationStatusDate",
    ]
    numeric_cols = [c for c in development.select_dtypes(include="number").columns if c not in categorical_cols]

    rows = []
    category_rows = []
    for col in development.columns:
        values = development[col]
        row = {
            "column": col,
            "source_type": str(raw_data[col].dtype),
            "analysis_type": str(values.dtype),
            "rows": len(values),
            "missing": int(values.isna().sum()),
            "missing_percent": float(values.isna().mean() * 100),
            "unique_nonmissing": int(values.nunique()),
        }
        if col in numeric_cols:
            finite = values[np.isfinite(values)]
            q1, q3 = finite.quantile(0.25), finite.quantile(0.75)
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            row.update({
                "minimum": float(finite.min()),
                "first_quartile": float(q1),
                "median": float(finite.median()),
                "third_quartile": float(q3),
                "maximum": float(finite.max()),
                "mean": float(finite.mean()),
                "standard_deviation": float(finite.std()),
                "skew": float(finite.skew()),
                "outside_iqr_limits": int(((finite < low) | (finite > high)).sum()),
            })
        else:
            for category, count in values.fillna("<MISSING>").astype(str).value_counts().items():
                category_rows.append({"column": col, "value": category, "count": int(count)})
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(category_rows).to_csv(output / "category_counts.csv", index=False)

    information = {
        "basis": "Shared deduplicated DEV partition after classification row validity rules.",
        "source_rows": len(raw_data),
        "source_columns": len(raw_data.columns),
        "clean_rows": len(clean_data),
        "dev_rows_before_classification_rules": len(dev_before_rules),
        "dev_cleaning_report": clean_report,
        "development_target_counts": {str(k): int(v) for k, v in development["IsCanceled"].value_counts().sort_index().items()},
        "development_positive_fraction": float(development["IsCanceled"].mean()),
    }
    (output / "summary.json").write_text(json.dumps(information, indent=2), encoding="utf-8")

    n_cols = 4
    n_rows = math.ceil(len(numeric_cols) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3 * n_rows))
    for ax, col in zip(axes.flat, numeric_cols):
        vals = development[col].replace([np.inf, -np.inf], np.nan).dropna()
        ax.hist(vals, bins=30, color="#246785", edgecolor="white")
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("Bookings")
    for ax in list(axes.flat)[len(numeric_cols):]:
        ax.set_visible(False)
    fig.suptitle("Numeric distributions (classification DEV partition)", fontsize=14)
    fig.tight_layout()
    fig.savefig(output / "numeric_distributions.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = development["IsCanceled"].value_counts().reindex([0, 1], fill_value=0)
    bars = ax.bar(["Not canceled (0)", "Canceled (1)"], counts, color=["#246785", "#ba5d36"])
    ax.bar_label(bars)
    ax.set_ylabel("Bookings")
    ax.set_title("IsCanceled (classification DEV partition)")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    fig.savefig(output / "target_distribution.png", dpi=140)
    plt.close(fig)

    print(json.dumps(information, indent=2))
    return information
