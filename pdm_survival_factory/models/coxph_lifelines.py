from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from pdm_survival_factory.models.base import FitContext


@dataclass
class CoxPHLifelines:
    params: Dict[str, Any]

    def __post_init__(self) -> None:
        try:
            from lifelines import CoxPHFitter  # type: ignore
        except Exception as e:
            raise ImportError("lifelines is required for CoxPHLifelines") from e
        self._CoxPHFitter = CoxPHFitter
        self._model: Optional[Any] = None
        self._ctx: Optional[FitContext] = None

    def fit(self, df: pd.DataFrame, ctx: FitContext) -> None:
        self._ctx = ctx
        cols = ctx.feature_cols + [ctx.time_col, ctx.event_col]
        d = df[cols].copy()
        m = self._CoxPHFitter(**self.params)
        m.fit(d, duration_col=ctx.time_col, event_col=ctx.event_col)
        self._model = m

    def predict_risk(self, df: pd.DataFrame, horizon: int) -> np.ndarray:
        if self._model is None or self._ctx is None:
            raise RuntimeError("model not fit")
        x = df[self._ctx.feature_cols]
        r = self._model.predict_partial_hazard(x).to_numpy().reshape(-1)
        return r.astype(float)

    def predict_survival(self, df: pd.DataFrame, times: np.ndarray) -> np.ndarray:
        if self._model is None or self._ctx is None:
            raise RuntimeError("model not fit")
        x = df[self._ctx.feature_cols]
        sf = self._model.predict_survival_function(x, times=times.astype(float))
        out = sf.to_numpy().T
        return out.astype(float)


