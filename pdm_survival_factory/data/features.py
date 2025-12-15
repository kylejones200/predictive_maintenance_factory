from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureSpec:
    tier: int
    scale: str
    # Defaults for Tier 2/3; can be overridden in configs if needed.
    lags: Tuple[int, ...] = (1, 3, 5)
    windows: Tuple[int, ...] = (5, 10)


def _standardize(train: pd.DataFrame, other: pd.DataFrame, cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    mu = train[cols].mean()
    sd = train[cols].std(ddof=0).replace(0.0, 1.0)
    a = train.copy()
    b = other.copy()
    # Fill NaNs with column means to avoid missing values for downstream models
    a[cols] = a[cols].fillna(mu)
    b[cols] = b[cols].fillna(mu)
    a[cols] = (a[cols] - mu) / sd
    b[cols] = (b[cols] - mu) / sd
    return a, b


def select_feature_cols(df: pd.DataFrame) -> List[str]:
    """Base feature columns: raw sensors and settings."""
    base = [c for c in df.columns if c.startswith("s_") or c.startswith("set_")]
    return sorted(base)


def _add_lags(df: pd.DataFrame, cols: List[str], lags: Tuple[int, ...]) -> pd.DataFrame:
    """Add lag features per engine for the given columns."""
    out = df.copy()
    if not lags:
        return out
    g = out.groupby("engine_id", group_keys=False)
    for lag in lags:
        for c in cols:
            out[f"{c}_lag{lag}"] = g[c].shift(lag)
    return out


def _add_rolls(df: pd.DataFrame, cols: List[str], windows: Tuple[int, ...]) -> pd.DataFrame:
    """Add rolling mean features per engine for the given columns."""
    out = df.copy()
    if not windows:
        return out
    g = out.groupby("engine_id", group_keys=False)
    for w in windows:
        for c in cols:
            out[f"{c}_roll{w}_mean"] = g[c].transform(lambda s: s.rolling(window=w, min_periods=1).mean())
    return out


def build_features(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    spec: FeatureSpec,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Build features for the requested tier.

    Tier 1: raw sensors + settings (variance filtered and optionally scaled).
    Tier 2: Tier 1 + per-sensor lag features.
    Tier 3: Tier 2 + per-sensor rolling mean features.
    """
    if spec.tier not in (1, 2, 3):
        raise ValueError("tier must be 1, 2, or 3")

    # Base feature columns from raw data
    base_cols = select_feature_cols(train)

    # Tier-specific feature construction on each split separately to avoid leakage.
    if spec.tier == 1:
        feat_train = train.copy()
        feat_valid = valid.copy()
        feat_test = test.copy()
        feat_cols = base_cols
    elif spec.tier == 2:
        feat_train = _add_lags(train, base_cols, spec.lags)
        feat_valid = _add_lags(valid, base_cols, spec.lags)
        feat_test = _add_lags(test, base_cols, spec.lags)
        feat_cols = [c for c in feat_train.columns if c.startswith("s_") or c.startswith("set_")]
    else:  # tier 3
        tmp_train = _add_lags(train, base_cols, spec.lags)
        tmp_valid = _add_lags(valid, base_cols, spec.lags)
        tmp_test = _add_lags(test, base_cols, spec.lags)

        feat_train = _add_rolls(tmp_train, base_cols, spec.windows)
        feat_valid = _add_rolls(tmp_valid, base_cols, spec.windows)
        feat_test = _add_rolls(tmp_test, base_cols, spec.windows)
        feat_cols = [c for c in feat_train.columns if c.startswith("s_") or c.startswith("set_")]

    # Drop near-constant columns (low variance harms CoxPH convergence)
    var = feat_train[feat_cols].var(ddof=0)
    keep = var[var > 1e-8].index.tolist()
    feat_cols = keep

    if spec.scale == "none":
        # Even without scaling, fill NaNs with train means to keep models happy.
        mu = feat_train[feat_cols].mean()
        for df in (feat_train, feat_valid, feat_test):
            df[feat_cols] = df[feat_cols].fillna(mu)
        return feat_train, feat_valid, feat_test, feat_cols
    if spec.scale == "standard":
        train2, valid2 = _standardize(feat_train, feat_valid, feat_cols)
        train3, test2 = _standardize(train2, feat_test, feat_cols)
        return train3, valid2, test2, feat_cols

    raise ValueError("scale must be none or standard")


