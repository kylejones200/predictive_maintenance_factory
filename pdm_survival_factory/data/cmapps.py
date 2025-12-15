from __future__ import annotations

from pathlib import Path

import pandas as pd


FD_COLS = (
    ["engine_id", "cycle"]
    + [f"set_{i}" for i in range(1, 4)]
    + [f"s_{i}" for i in range(1, 22)]
)


def load_fd_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    df = pd.read_csv(p, sep=r"\s+", header=None)
    df = df.iloc[:, : len(FD_COLS)]
    df.columns = FD_COLS
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def add_time_to_event(df: pd.DataFrame, time_col: str, event_col: str) -> pd.DataFrame:
    out = df.copy()
    max_cycle = out.groupby("engine_id")["cycle"].transform("max")
    out[time_col] = (max_cycle - out["cycle"]).astype(int)
    out[event_col] = 1
    return out


def load_cmapps_fd003(data_dir: str | Path, time_col: str, event_col: str) -> pd.DataFrame:
    d = Path(data_dir)
    train_file = d / "train_FD003.txt"
    df = load_fd_csv(train_file)
    df = add_time_to_event(df, time_col=time_col, event_col=event_col)
    return df


