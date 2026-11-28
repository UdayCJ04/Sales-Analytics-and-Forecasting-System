"""Evaluation metrics and chronological time-series splitting utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def chronological_split(
    df: pd.DataFrame,
    val_days: int = 90,
    test_days: int = 90,
    date_col: str = "date",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered DataFrame into train, validation, and test sets without shuffling."""
    ordered = df.sort_values(date_col).reset_index(drop=True)
    total = len(ordered)
    if val_days <= 0 or test_days <= 0 or (val_days + test_days) >= total:
        raise ValueError(
            f"Invalid split sizes val_days={val_days}, test_days={test_days} for {total} rows."
        )

    train_end = total - val_days - test_days
    val_end = total - test_days
    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()
    return train_df, val_df, test_df


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute MAE, RMSE, and safe MAPE (excluding zero actuals to avoid division by zero)."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if actual.shape != pred.shape:
        raise ValueError(f"Shape mismatch: actual {actual.shape} vs pred {pred.shape}")

    mae = float(mean_absolute_error(actual, pred))
    rmse = float(root_mean_squared_error(actual, pred))

    nonzero_mask = actual > 0
    if nonzero_mask.any():
        mape = float(
            np.mean(np.abs((actual[nonzero_mask] - pred[nonzero_mask]) / actual[nonzero_mask]))
            * 100.0
        )
    else:
        mape = float("nan")

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2) if not np.isnan(mape) else float("nan"),
        "n_obs": int(len(actual)),
        "n_nonzero_mape": int(nonzero_mask.sum()),
    }
