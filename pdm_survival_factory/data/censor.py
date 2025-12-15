from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CensorSpec:
    mode: str
    level: Optional[str] = None
    seed: int = 0


def _level_to_frac(level: str) -> float:
    m = {"light": 0.15, "medium": 0.35, "heavy": 0.55}
    if level not in m:
        raise ValueError("level must be light, medium, or heavy")
    return float(m[level])


def apply_truncate_censor(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    spec: CensorSpec,
) -> pd.DataFrame:
    if spec.level is None:
        raise ValueError("level is required for truncate")
    frac = _level_to_frac(spec.level)
    rng = np.random.default_rng(spec.seed)

    out = df.copy()
    out["_max_cycle"] = out.groupby("engine_id")["cycle"].transform("max")
    out["_cut"] = out.groupby("engine_id")["_max_cycle"].transform(
        lambda s: int(rng.integers(low=max(2, int((1 - frac) * int(s.iloc[0]))), high=int(s.iloc[0]) + 1))
    )

    cens = out["cycle"] > out["_cut"]
    out.loc[cens, event_col] = 0

    max_keep = out.groupby("engine_id")["_cut"].transform("max")
    keep = out["cycle"] <= max_keep
    out = out[keep].copy()

    out = out.drop(columns=["_max_cycle", "_cut"])
    return out


def apply_censor(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    mode: str,
    level: Optional[str],
    seed: int,
) -> pd.DataFrame:
    if mode == "none":
        return df.copy()
    if mode == "truncate":
        return apply_truncate_censor(df, time_col, event_col, CensorSpec(mode=mode, level=level, seed=seed))
    raise ValueError("mode must be none or truncate")


