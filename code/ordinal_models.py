
"""
High-level wrappers to train and evaluate ordinal ensembles on CMAPSS datasets.

This ties together:
- feature engineering (`code.feature_engineering`)
- model training (`code.model_training`)
- evaluation (`code.evaluation`)

and mirrors the averaging-ensemble pattern from the turbofan hybrid/ensemble article.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from code.feature_engineering import (
    compute_rul,
    default_sensor_cols,
    label_health_state,
    scale_sensors_minmax,
)
from code.model_training import OrdinalModels, train_ordinal_ensemble
from code.evaluation import evaluate_ordinal_predictions


def load_fd_ordinal(
    subset: str,
    data_dir: Path | str = "CMAPSS",
    sensors: Iterable[str] | None = None,
    bins: Optional[Tuple[int, int, int, int]] = None,
    label_values: Optional[Tuple[int, int, int]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Load a CMAPSS FD00X training set and construct ordinal health labels.

    Args:
        subset: One of "FD001", "FD002", "FD003", "FD004".
        data_dir: Directory containing CMAPSS train files.
        sensors: Optional list of sensor columns to keep; defaults to all.
        bins: Optional RUL bin edges for health states.
        label_values: Optional numeric labels for the bins.
    """
    subset = subset.upper()
    if not subset.startswith("FD00"):
        raise ValueError(f"Unexpected subset name {subset!r}; expected like 'FD003'.")

    data_dir = Path(data_dir)
    train_path = data_dir / f"train_{subset}.txt"

    cols = ["unit", "cycle"] + [f"op_setting_{i}" for i in range(1, 3 + 1)] + default_sensor_cols()
    df = pd.read_csv(train_path, sep=r"\s+", header=None, names=cols)

    df = compute_rul(df, unit_col="unit", cycle_col="cycle")

    # Default policy: [-1, 10, 30, inf] -> [2, 1, 0] (Distress, Warning, Healthy)
    if bins is None:
        bins = (-1, 10, 30, 10_000)
    if label_values is None:
        label_values = (2, 1, 0)
    df = label_health_state(df, rul_col="RUL", bins=bins, labels=label_values)

    sensor_cols = list(sensors) if sensors is not None else default_sensor_cols()
    df, _ = scale_sensors_minmax(df, sensor_cols)
    return df, sensor_cols


def load_fd003_ordinal(
    data_dir: Path | str = "CMAPSS",
    sensors: Iterable[str] | None = None,
    bins: Optional[Tuple[int, int, int, int]] = None,
    label_values: Optional[Tuple[int, int, int]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Backwards-compatible shim that calls `load_fd_ordinal('FD003', ...)`.
    """
    return load_fd_ordinal("FD003", data_dir=data_dir, sensors=sensors, bins=bins, label_values=label_values)


def run_fd003_ordinal_ensemble(
    data_dir: Path | str = "CMAPSS",
    sensors: Iterable[str] | None = None,
    test_size: float = 0.2,
    shuffle: bool = False,
) -> Dict[str, float]:
    """
    End-to-end helper:
      - load FD003
      - build simple feature matrix (scaled sensors)
      - train mord + LightGBM ensemble
      - report accuracy and MAE of the averaged predictions

    Returns a dict with accuracy and MAE.
    """
    df, sensor_cols = load_fd003_ordinal(data_dir=data_dir, sensors=sensors)
    X = df[sensor_cols]
    y = df["HealthState"].astype(int)

    models, splits = train_ordinal_ensemble(X, y, test_size=test_size, shuffle=shuffle)
    X_test = splits["X_test"]
    y_test = splits["y_test"].to_numpy()

    y_pred = models.predict_avg(X_test)
    metrics = evaluate_ordinal_predictions(y_test, y_pred)
    return metrics


__all__ = ["load_fd_ordinal", "load_fd003_ordinal", "run_fd003_ordinal_ensemble", "OrdinalModels"]


