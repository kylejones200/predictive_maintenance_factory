
"""
Feature engineering helpers for turbofan CMAPSS FD003 style data.

This module is distilled from the RUL and health-state examples in
`archive/sources/` (e.g., the hybrid/ensemble turbofan chapter), and is
meant to provide small, reusable transforms rather than a full pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


SENSOR_COL_TEMPLATE = "sensor_{i}"


def default_sensor_cols(n_sensors: int = 21) -> List[str]:
    """Return the standard CMAPSS sensor column names."""
    return [f"sensor_{i}" for i in range(1, n_sensors + 1)]


def compute_rul(df: pd.DataFrame, unit_col: str = "unit", cycle_col: str = "cycle") -> pd.DataFrame:
    """
    Compute Remaining Useful Life (RUL) per row given unit and cycle columns.

    This mirrors the logic used across the notebooks and articles:
    RUL = max_cycle(unit) - cycle.
    """
    out = df.copy()
    max_cycle = out.groupby(unit_col)[cycle_col].max().reset_index()
    max_cycle.columns = [unit_col, "max_cycle"]
    out = out.merge(max_cycle, on=unit_col)
    out["RUL"] = out["max_cycle"] - out[cycle_col]
    return out


def label_health_state(
    df: pd.DataFrame,
    rul_col: str = "RUL",
    bins: Tuple[int, int, int, int] = (-1, 10, 30, 10_000),
    labels: Tuple[int, int, int] = (2, 1, 0),
    out_col: str = "HealthState",
) -> pd.DataFrame:
    """
    Bin RUL into ordered health states (Healthy, Warning, Distress).

    Defaults follow the Medium/notes examples:
      - Distress (2) when RUL <= 10
      - Warning (1) when 10 < RUL <= 30
      - Healthy (0) when RUL > 30
    """
    if len(bins) != 4 or len(labels) != 3:
        raise ValueError("bins must have length 4 and labels length 3 for 3-class health states")

    out = df.copy()
    out[out_col] = pd.cut(out[rul_col], bins=list(bins), labels=list(labels)).astype(int)
    return out


@dataclass
class SensorScaler:
    """
    Convenience wrapper around MinMaxScaler for sensor-only scaling.
    """

    scaler: MinMaxScaler
    sensor_cols: List[str]

    @classmethod
    def fit(cls, df: pd.DataFrame, sensor_cols: Iterable[str]) -> "SensorScaler":
        cols = list(sensor_cols)
        scaler = MinMaxScaler()
        scaler.fit(df[cols].values)
        return cls(scaler=scaler, sensor_cols=cols)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.sensor_cols] = self.scaler.transform(out[self.sensor_cols].values)
        return out


def scale_sensors_minmax(df: pd.DataFrame, sensor_cols: Iterable[str]) -> Tuple[pd.DataFrame, SensorScaler]:
    """
    Fit a MinMaxScaler on the given sensor columns and transform the frame.
    Returns (transformed_df, scaler).
    """
    scaler = SensorScaler.fit(df, sensor_cols)
    out = scaler.transform(df)
    return out, scaler


__all__ = [
    "default_sensor_cols",
    "compute_rul",
    "label_health_state",
    "SensorScaler",
    "scale_sensors_minmax",
]


