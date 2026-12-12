"""Metrics and cross-validation for Task A."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_validate

SCORING = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

# same columns for baseline / tuned / PCA rows -> easy comparison tables later
RESULT_COLUMNS = [
    "task", "model", "config", "representation", "n_train", "params",
    "cv_mae_mean", "cv_mae_std", "cv_mse_mean", "cv_mse_std",
    "cv_rmse_mean", "cv_rmse_std", "cv_r2_mean", "cv_r2_std",
    "fit_time_s",
    "test_mae", "test_mse", "test_rmse", "test_r2",   # filled ONCE at the very end
]


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(y_true, y_pred),
    }


def make_cv(n_splits: int, seed: int) -> KFold:
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cross_validate_pipeline(pipe, X, y, n_splits=5, seed=42, n_jobs=1) -> dict:
    """K-fold CV on the DEV data. The pipeline is re-fitted inside every fold,
    so imputer / scaler / encoder statistics never see the validation fold."""
    res = cross_validate(
        pipe, X, y, cv=make_cv(n_splits, seed), scoring=SCORING,
        n_jobs=n_jobs, return_train_score=False,
    )
    summary = {}
    for key in SCORING:
        vals = res[f"test_{key}"]
        vals = -vals if key in ("mae", "mse", "rmse") else vals  # sklearn returns negatives
        summary[f"cv_{key}_mean"] = float(np.mean(vals))
        summary[f"cv_{key}_std"] = float(np.std(vals))
    summary["fit_time_s"] = float(np.mean(res["fit_time"]))
    return summary


def cv_predictions(pipe, X, y, n_splits=5, seed=42, n_jobs=1) -> pd.Series:
    """Out-of-fold predictions on dev (for diagnostic plots; no test data involved)."""
    pred = cross_val_predict(pipe, X, y, cv=make_cv(n_splits, seed), n_jobs=n_jobs)
    return pd.Series(pred, index=y.index, name="pred")


def upsert_results_csv(path, new_rows: pd.DataFrame, key_cols=("task", "model", "config", "representation")) -> pd.DataFrame:
    """Merge new_rows into an existing results CSV by key_cols (preserving other models)."""
    new_df = new_rows.reindex(columns=RESULT_COLUMNS)
    if path.exists():
        old_df = pd.read_csv(path).reindex(columns=RESULT_COLUMNS)
        keys = set(new_df[list(key_cols)].itertuples(index=False, name=None))
        keep_mask = ~old_df[list(key_cols)].apply(tuple, axis=1).isin(keys)
        combined = pd.concat([old_df[keep_mask], new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(path, index=False)
    return combined
