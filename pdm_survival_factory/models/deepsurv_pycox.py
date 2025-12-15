from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from pdm_survival_factory.models.base import FitContext


@dataclass
class DeepSurvPycox:
    params: Dict[str, Any]

    def __post_init__(self) -> None:
        try:
            import torch  # type: ignore
            from pycox.models import CoxPH  # type: ignore
        except Exception as e:
            raise ImportError("pycox and torch are required for DeepSurvPycox") from e
        self._torch = torch
        self._CoxPH = CoxPH
        self._model: Optional[Any] = None
        self._ctx: Optional[FitContext] = None

    def _net(self, in_features: int) -> Any:
        torch = self._torch
        h = int(self.params.get("hidden", 64))
        p = float(self.params.get("dropout", 0.1))
        net = torch.nn.Sequential(
            torch.nn.Linear(in_features, h),
            torch.nn.ReLU(),
            torch.nn.Dropout(p),
            torch.nn.Linear(h, h),
            torch.nn.ReLU(),
            torch.nn.Dropout(p),
            torch.nn.Linear(h, 1),
        )
        return net

    def fit(self, df: pd.DataFrame, ctx: FitContext) -> None:
        self._ctx = ctx
        x = df[ctx.feature_cols].to_numpy().astype("float32")
        t = df[ctx.time_col].to_numpy().astype("float32")
        e = df[ctx.event_col].to_numpy().astype("int64")

        net = self._net(x.shape[1])
        opt = self._torch.optim.Adam(net.parameters(), lr=float(self.params.get("lr", 1e-3)))
        model = self._CoxPH(net, opt)

        bs = int(self.params.get("batch_size", 256))
        epochs = int(self.params.get("epochs", 64))
        model.fit(x, (t, e), batch_size=bs, epochs=epochs, verbose=False)
        # Required for predict_surv_df
        model.compute_baseline_hazards()

        self._model = model

    def predict_risk(self, df: pd.DataFrame, horizon: int) -> np.ndarray:
        if self._model is None or self._ctx is None:
            raise RuntimeError("model not fit")
        x = df[self._ctx.feature_cols].to_numpy().astype("float32")
        r = self._model.predict(x).reshape(-1)
        return r.astype(float)

    def predict_survival(self, df: pd.DataFrame, times: np.ndarray) -> np.ndarray:
        if self._model is None or self._ctx is None:
            raise RuntimeError("model not fit")
        x = df[self._ctx.feature_cols].to_numpy().astype("float32")
        sf = self._model.predict_surv_df(x)
        idx = sf.index.to_numpy().astype(float)

        out = np.empty((x.shape[0], len(times)), dtype=float)
        for k, g in enumerate(times.astype(float)):
            j = int(np.searchsorted(idx, g, side="right") - 1)
            j = max(0, min(j, sf.shape[0] - 1))
            out[:, k] = sf.iloc[j].to_numpy()
        return out


