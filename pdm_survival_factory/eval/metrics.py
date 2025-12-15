from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def c_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    n = 0
    ok = 0
    t = time.astype(float)
    e = event.astype(int)
    r = risk.astype(float)

    for i in range(len(t)):
        for j in range(len(t)):
            if i == j:
                continue
            if e[i] != 1:
                continue
            if t[i] < t[j]:
                n += 1
                if r[i] > r[j]:
                    ok += 1
                elif r[i] == r[j]:
                    ok += 0.5
    if n == 0:
        return float("nan")
    return float(ok / n)


def integrated_brier_score(
    time: np.ndarray,
    event: np.ndarray,
    surv: np.ndarray,
    grid: np.ndarray,
) -> float:
    t = time.astype(float)
    e = event.astype(int)
    s = surv.astype(float)

    if s.shape != (len(t), len(grid)):
        raise ValueError("surv must have shape (n, len(grid))")

    bs = []
    for k, g in enumerate(grid.astype(float)):
        y = (t > g).astype(float)
        w = np.ones_like(y)
        if np.any(e == 0):
            w = np.ones_like(y)
        err = (y - s[:, k]) ** 2
        bs.append(np.average(err, weights=w))
    return float(np.mean(bs))


def eval_survival(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    grid: np.ndarray,
    risk_at_h: np.ndarray,
    surv_on_grid: np.ndarray,
) -> Dict[str, float]:
    t = df[time_col].to_numpy()
    e = df[event_col].to_numpy()
    out = {
        "c_index": c_index(t, e, risk_at_h),
        "ibs": integrated_brier_score(t, e, surv_on_grid, grid),
    }
    return out


