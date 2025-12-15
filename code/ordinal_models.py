
"""
High-level wrapper to train and evaluate an ordinal ensemble on FD003-style data.

This ties together:
- feature engineering (`code.feature_engineering`)
- model training (`code.model_training`)
- evaluation (`code.evaluation`)

and mirrors the averaging-ensemble pattern from the turbofan hybrid/ensemble article.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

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


def load_fd003_ordinal(
    data_dir: Path | str = "CMAPSS",
    sensors: Iterable[str] | None = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Load FD003 training data and construct basic ordinal health labels.

    This is intentionally minimal and mirrors the examples:
      - load `train_FD003.txt`
      - compute RUL
      - label health states
      - scale sensors to [0, 1]
    """
    data_dir = Path(data_dir)
    cols = ["unit", "cycle"] + [f"op_setting_{i}" for i in range(1, 3 + 1)] + default_sensor_cols()
    df = pd.read_csv(data_dir / "train_FD003.txt", sep=r"\s+", header=None, names=cols)

    df = compute_rul(df, unit_col="unit", cycle_col="cycle")
    df = label_health_state(df, rul_col="RUL")

    sensor_cols = list(sensors) if sensors is not None else default_sensor_cols()
    df, _ = scale_sensors_minmax(df, sensor_cols)
    return df, sensor_cols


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


__all__ = ["load_fd003_ordinal", "run_fd003_ordinal_ensemble", "OrdinalModels"]


