from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from pdm_survival_factory.models.base import FitContext


@dataclass
class LogisticHazardPycox:
    params: Dict[str, Any]

    def __post_init__(self) -> None:
        try:
            import torch  # type: ignore
            from pycox.models import LogisticHazard  # type: ignore
        except Exception as e:
            raise ImportError("pycox and torch are required for LogisticHazardPycox") from e
        self._torch = torch
        self._LogisticHazard = LogisticHazard
        self._model: Optional[Any] = None
        self._ctx: Optional[FitContext] = None
        self._labtrans: Optional[Any] = None
        self._num_durations = int(self.params.get("num_durations", 50))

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
            torch.nn.Linear(h, self._num_durations),
        )
        return net

    def fit(self, df: pd.DataFrame, ctx: FitContext) -> None:
        self._ctx = ctx
        x = df[ctx.feature_cols].to_numpy().astype("float32")
        t = df[ctx.time_col].to_numpy().astype("float32")
        e = df[ctx.event_col].to_numpy().astype("int64")

        labtrans = self._LogisticHazard.label_transform(self._num_durations)
        y = labtrans.fit_transform(t, e)

        net = self._net(x.shape[1])
        opt = self._torch.optim.Adam(net.parameters(), lr=float(self.params.get("lr", 1e-3)))
        model = self._LogisticHazard(net, opt, duration_index=labtrans.cuts)

        bs = int(self.params.get("batch_size", 256))
        epochs = int(self.params.get("epochs", 64))
        model.fit(x, y, batch_size=bs, epochs=epochs, verbose=False)

        self._model = model
        self._labtrans = labtrans

    def predict_survival(self, df: pd.DataFrame, times: np.ndarray) -> np.ndarray:
        if self._model is None or self._ctx is None or self._labtrans is None:
            raise RuntimeError("model not fit")
        x = df[self._ctx.feature_cols].to_numpy().astype("float32")
        sf = self._model.predict_surv_df(x)
        cuts = self._labtrans.cuts.astype(float)

        out = np.empty((x.shape[0], len(times)), dtype=float)
        for k, g in enumerate(times.astype(float)):
            j = int(np.searchsorted(cuts, g, side="right") - 1)
            j = max(0, min(j, sf.shape[0] - 1))
            out[:, k] = sf.iloc[j].to_numpy()
        return out

    def predict_risk(self, df: pd.DataFrame, horizon: int) -> np.ndarray:
        s = self.predict_survival(df, np.array([horizon], dtype=int))[:, 0]
        return (1.0 - s).astype(float)


