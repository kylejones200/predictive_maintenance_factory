
"""
Model training helpers for ordinal health-state prediction on turbofan data.

These functions are based on the ensemble examples in
`archive/sources/hybrid and ensemble models for turbofans.md.bak`,
wrapping mord's LogisticIT and LightGBM into reusable utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def _require_mord():
    try:
        import mord as m  # type: ignore
    except Exception as e:  # pragma: no cover - import guard
        raise ImportError("mord is required for ordinal logistic regression models") from e
    return m


def _require_lightgbm():
    try:
        import lightgbm as lgb  # type: ignore
    except Exception as e:  # pragma: no cover - import guard
        raise ImportError("lightgbm is required for gradient boosting models") from e
    return lgb


@dataclass
class OrdinalModels:
    """
    Container for the base ordinal models:
      - LogisticIT (mord)
      - LightGBM regressor (rounded to classes)
    """

    logit: Any
    gbm: Any
    n_classes: int

    def predict_logit(self, X: pd.DataFrame) -> np.ndarray:
        return self.logit.predict(X)

    def predict_gbm(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.gbm.predict(X)
        # Handle both regression output (1D) and multiclass probabilities (2D)
        if raw.ndim == 2:
            # Multiclass: take argmax
            return np.argmax(raw, axis=1).astype(int)
        else:
            # Regression: round and clip
            return np.round(raw).clip(0, self.n_classes - 1).astype(int)

    def predict_avg(self, X: pd.DataFrame) -> np.ndarray:
        a = self.predict_logit(X)
        b = self.predict_gbm(X)
        avg = ((a + b) / 2.0).round().clip(0, self.n_classes - 1).astype(int)
        return avg


def train_ordinal_ensemble(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    shuffle: bool = False,
    random_state: int = 42,
    gbm_params: Optional[Dict[str, Any]] = None,
    num_boost_round: int = 100,
) -> Tuple[OrdinalModels, Dict[str, Any]]:
    """
    Train the simple averaging ensemble from the turbofan article:
      - mord.LogisticIT
      - LightGBM (L1 regression, rounded to class labels)

    You can override LightGBM hyperparameters via `gbm_params`, and optionally
    set `num_boost_round`. If `gbm_params` contains a `num_boost_round` key, it
    takes precedence over the `num_boost_round` argument.
    """
    m = _require_mord()
    lgb = _require_lightgbm()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, shuffle=shuffle, test_size=test_size, random_state=random_state
    )

    # Logistic ordinal regression
    model_logit = m.LogisticIT()
    model_logit.fit(X_train, y_train)

    # Gradient boosting regression
    train_data = lgb.Dataset(X_train, label=y_train)

    base_params: Dict[str, Any] = {"objective": "regression_l1", "verbosity": -1}
    if gbm_params is not None:
        params = {**base_params, **gbm_params}
    else:
        params = base_params

    num_rounds = int(params.pop("num_boost_round", num_boost_round))
    model_gbm = lgb.train(params, train_data, num_boost_round=num_rounds)

    models = OrdinalModels(logit=model_logit, gbm=model_gbm, n_classes=int(y.max()) + 1)

    info: Dict[str, Any] = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
    return models, info


__all__ = [
    "OrdinalModels",
    "train_ordinal_ensemble",
]


