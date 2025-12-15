"""
Sequence models for turbofan distress classification, refactored from
`sources/predictive_maintenance_fixed.py` into a reusable module.

Note: This module depends on TensorFlow/Keras. Install tensorflow before use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.models import Sequential

np.random.seed(42)

# Minimal plotting defaults (in line with the project's style guide)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    }
)


def load_fd001(data_dir: Path | str = ".") -> pd.DataFrame:
    """
    Load NASA CMAPSS FD001 data and compute RUL + distress label.
    """
    data_dir = Path(data_dir)
    try:
        df = pd.read_csv(data_dir / "train_FD001.txt", sep=r"\s+", header=None)
        df.dropna(axis=1, inplace=True)
        df.columns = ["unit", "time", "op_setting_1", "op_setting_2", "op_setting_3"] + [
            f"sensor_{i}" for i in range(1, 22)
        ]
        rul = pd.read_csv(data_dir / "RUL_FD001.txt", header=None)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"NASA CMAPSS FD001 files not found in {data_dir}. "
            "Expected train_FD001.txt and RUL_FD001.txt."
        ) from e

    rul.columns = ["max_RUL"]
    rul["unit"] = rul.index + 1
    last_cycle = df.groupby("unit")["time"].max().reset_index().rename(columns={"time": "max_time"})
    df = df.merge(last_cycle, on="unit")
    df["RUL"] = df["max_time"] - df["time"]
    df["distress"] = df["RUL"] < 20
    return df


def make_rf_sequences(df: pd.DataFrame, sensor: str, window: int = 30) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, y, units = [], [], []
    for uid, g in df.groupby("unit"):
        vals = g[sensor].values
        target = g["distress"].values
        for i in range(len(vals) - window):
            X.append(vals[i : i + window])
            y.append(target[i + window])
            units.append(uid)
    return np.array(X), np.array(y), np.array(units)


def make_lstm_sequences(df: pd.DataFrame, sensor_cols: Iterable[str], window: int = 30) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sensor_cols = list(sensor_cols)
    X, y, units = [], [], []
    for uid, g in df.groupby("unit"):
        vals = g[sensor_cols].values
        target = g["distress"].values
        for i in range(len(vals) - window):
            X.append(vals[i : i + window])
            y.append(target[i + window])
            units.append(uid)
    return np.array(X), np.array(y), np.array(units)


def unit_time_series_splits(units: np.ndarray, n_splits: int = 5):
    """
    Grouped chronological splits by unit.
    """
    unique_units = np.array(sorted(pd.unique(units)))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    for tr_u, te_u in tscv.split(unique_units):
        tr_set, te_set = set(unique_units[tr_u]), set(unique_units[te_u])
        train_idx = np.where(np.isin(units, list(tr_set)))[0]
        test_idx = np.where(np.isin(units, list(te_set)))[0]
        yield train_idx, test_idx


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_hat = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_hat)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "f1": float(f1_score(y_true, y_hat)) if len(np.unique(y_hat)) > 1 else float("nan"),
    }


def run_rf_experiment(df: pd.DataFrame, sensor: str = "sensor_9", window: int = 30, n_splits: int = 5) -> Dict[str, float]:
    X_rf, y_rf, u_rf = make_rf_sequences(df, sensor, window=window)
    results: List[Dict[str, float]] = []
    for tr, te in unit_time_series_splits(u_rf, n_splits=n_splits):
        Xtr, Xte, ytr, yte = X_rf[tr], X_rf[te], y_rf[tr], y_rf[te]
        clf = RandomForestClassifier(n_estimators=200, random_state=42)
        clf.fit(Xtr, ytr)
        yprob = clf.predict_proba(Xte)[:, 1]
        results.append(compute_metrics(yte, yprob))
    return {k: float(np.nanmean([m[k] for m in results])) for k in results[0]}


def run_lstm_experiment(
    df: pd.DataFrame,
    sensor_cols: Iterable[str],
    window: int = 30,
    n_splits: int = 5,
) -> Dict[str, float]:
    sensor_cols = list(sensor_cols)
    X, y, u = make_lstm_sequences(df, sensor_cols, window=window)
    results: List[Dict[str, float]] = []
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=0),
    ]

    for tr, te in unit_time_series_splits(u, n_splits=n_splits):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        n_features = Xtr.shape[2]
        Xtrf = Xtr.reshape(-1, n_features)
        Xtef = Xte.reshape(-1, n_features)
        scaler = StandardScaler().fit(Xtrf)
        Xtr_s = scaler.transform(Xtrf).reshape(Xtr.shape)
        Xte_s = scaler.transform(Xtef).reshape(Xte.shape)
        pca = PCA(n_components=3).fit(Xtr_s.reshape(-1, n_features))
        Xtr_seq = pca.transform(Xtr_s.reshape(-1, n_features)).reshape(Xtr.shape[0], Xtr.shape[1], 3)
        Xte_seq = pca.transform(Xte_s.reshape(-1, n_features)).reshape(Xte.shape[0], Xte.shape[1], 3)

        model = Sequential([LSTM(64, input_shape=(Xtr_seq.shape[1], Xtr_seq.shape[2])), Dense(1, activation="sigmoid")])
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        model.fit(
            Xtr_seq,
            ytr,
            epochs=20,
            batch_size=32,
            shuffle=False,
            validation_data=(Xte_seq, yte),
            callbacks=callbacks,
            verbose=0,
        )
        yprob = model.predict(Xte_seq, verbose=0).flatten()
        results.append(compute_metrics(yte, yprob))

    return {k: float(np.nanmean([m[k] for m in results])) for k in results[0]}


__all__ = [
    "load_fd001",
    "make_rf_sequences",
    "make_lstm_sequences",
    "unit_time_series_splits",
    "compute_metrics",
    "run_rf_experiment",
    "run_lstm_experiment",
]


