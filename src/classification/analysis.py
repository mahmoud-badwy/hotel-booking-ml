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


def analyze(cfg=None):
    cfg = cfg or load_config()
    raw_data = load_raw(cfg)
    clean_data = load_clean_data(cfg)
    development_indices, _ = get_splits(cfg, clean_data)
    development = clean_data.iloc[development_indices].copy()
    output = resolve(cfg["paths"]["outputs_dir"]) / "classification" / "reviewed_m2" / "eda"
    output.mkdir(parents=True, exist_ok=True)
    categorical_columns = ["ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "ReservedRoomType", "AssignedRoomType", "DepositType", "Agent", "Company", "CustomerType", "ReservationStatus", "ReservationStatusDate"]
    numeric_columns = [column for column in development.select_dtypes(include="number").columns if column not in categorical_columns]
    rows = []
    category_rows = []
    for column in development.columns:
        values = development[column]
        row = {
            "column": column,
            "source_type": str(raw_data[column].dtype),
            "analysis_type": str(values.dtype),
            "rows": len(values),
            "missing": int(values.isna().sum()),
            "missing_percent": float(values.isna().mean() * 100),
            "unique_nonmissing": int(values.nunique()),
        }
        if column in numeric_columns:
            finite_values = values[np.isfinite(values)]
            first_quartile = finite_values.quantile(0.25)
            third_quartile = finite_values.quantile(0.75)
            interquartile_range = third_quartile - first_quartile
            lower_limit = first_quartile - 1.5 * interquartile_range
            upper_limit = third_quartile + 1.5 * interquartile_range
            row.update({
                "minimum": float(finite_values.min()),
                "first_quartile": float(first_quartile),
                "median": float(finite_values.median()),
                "third_quartile": float(third_quartile),
                "maximum": float(finite_values.max()),
                "mean": float(finite_values.mean()),
                "standard_deviation": float(finite_values.std()),
                "skew": float(finite_values.skew()),
                "negative_values": int((finite_values < 0).sum()),
                "zero_values": int((finite_values == 0).sum()),
                "nonfinite_nonmissing": int((values.notna() & ~np.isfinite(values)).sum()),
                "fractional_values": int((finite_values % 1 != 0).sum()),
                "iqr_lower_limit": float(lower_limit),
                "iqr_upper_limit": float(upper_limit),
                "outside_iqr_limits": int(((finite_values < lower_limit) | (finite_values > upper_limit)).sum()),
            })
        else:
            counts = values.fillna("<MISSING>").astype(str).value_counts()
            for category, count in counts.items():
                category_rows.append({"column": column, "value": category, "count": int(count)})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(category_rows).to_csv(output / "category_counts.csv", index=False)
    arrival_dates = pd.to_datetime(
        development["ArrivalDateYear"].astype(str) + "-" + development["ArrivalDateMonth"] + "-" + development["ArrivalDateDayOfMonth"].astype(str),
        format="%Y-%B-%d", errors="coerce",
    )
    invalid_values = {
        "invalid_target_labels": int((~development["IsCanceled"].isin([0, 1])).sum()),
        "invalid_repeat_guest_labels": int((~development["IsRepeatedGuest"].isin([0, 1])).sum()),
        "invalid_arrival_dates": int(arrival_dates.isna().sum()),
        "invalid_arrival_week_numbers": int((~development["ArrivalDateWeekNumber"].between(1, 53)).sum()),
        "invalid_status_dates": int(pd.to_datetime(development["ReservationStatusDate"], errors="coerce").isna().sum()),
        "negative_adr": int((development["ADR"] < 0).sum()),
        "zero_guest_bookings": int((development[["Adults", "Children", "Babies"]].fillna(0).sum(axis=1) == 0).sum()),
        "zero_night_bookings": int((development[["StaysInWeekendNights", "StaysInWeekNights"]].sum(axis=1) == 0).sum()),
    }
    count_columns = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "BookingChanges", "DaysInWaitingList", "RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
    for column in count_columns:
        invalid_values[column + "_negative"] = int((development[column] < 0).sum())
        invalid_values[column + "_fractional"] = int((development[column].dropna() % 1 != 0).sum())
    information = {
        "distribution_statistics_basis": "Shared cleaned development partition only; no held-out distributions or labels are used for EDA.",
        "full_file_checks_basis": "Dimensions, source schema and duplicate counts only.",
        "source_rows": len(raw_data),
        "source_column_count": len(raw_data.columns),
        "source_columns": list(raw_data.columns),
        "raw_exact_duplicate_rows": int(raw_data.duplicated().sum()),
        "normalized_duplicate_rows_removed": len(raw_data) - len(clean_data),
        "clean_rows": len(clean_data),
        "development_rows": len(development),
        "development_target_counts": {str(label): int(count) for label, count in development["IsCanceled"].value_counts().sort_index().items()},
        "development_positive_fraction": float(development["IsCanceled"].mean()),
        "development_missing_cells": int(development.isna().sum().sum()),
        "development_unusual_values": invalid_values,
        "outlier_policy": "IQR flags describe observations; no rows are removed because of outliers, ADR, missing guests or final outcomes.",
        "categorical_id_policy": "Agent and Company are identifiers, not continuous measurements. Their category counts are reported.",
        "model_input_policy": "The primary model uses only the predeclared booking-entry date components and repeat-guest flag. All other source columns are descriptive EDA only.",
    }
    (output / "summary.json").write_text(json.dumps(information, indent=2), encoding="utf-8")
    figure, axes = plt.subplots(math.ceil(len(numeric_columns) / 4), 4, figsize=(16, 3 * math.ceil(len(numeric_columns) / 4)))
    for axis, column in zip(axes.flat, numeric_columns):
        values = development[column].replace([np.inf, -np.inf], np.nan).dropna()
        axis.hist(values, bins=30, color="#246785", edgecolor="white")
        axis.set_title(column, fontsize=10)
        axis.set_ylabel("Bookings")
    for axis in list(axes.flat)[len(numeric_columns):]:
        axis.set_visible(False)
    figure.suptitle("Source numeric distributions: development partition", fontsize=15)
    figure.tight_layout()
    figure.savefig(output / "numeric_distributions.png", dpi=140)
    plt.close(figure)
    missing = summary.set_index("column")["missing_percent"].sort_values(ascending=False)
    figure, axis = plt.subplots(figsize=(11, 5))
    missing.plot.bar(ax=axis, color="#246785")
    axis.set_title("Missing values after shared normalization: development partition")
    axis.set_ylabel("Missing observations (%)")
    axis.set_xlabel("")
    figure.tight_layout()
    figure.savefig(output / "missing_values.png", dpi=140)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(6, 4))
    target_counts = development["IsCanceled"].value_counts().reindex([0, 1], fill_value=0)
    bars = axis.bar(["Not canceled (0)", "Canceled (1)"], target_counts, color=["#246785", "#ba5d36"])
    axis.bar_label(bars)
    axis.set_ylabel("Bookings")
    axis.set_title("IsCanceled: development partition")
    axis.set_ylim(0, target_counts.max() * 1.15)
    figure.tight_layout()
    figure.savefig(output / "target_distribution.png", dpi=140)
    plt.close(figure)
    print(json.dumps(information, indent=2))
    print("Detailed analysis:", output)
    return information
