from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Protocol

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FitContext:
    feature_cols: list[str]
    time_col: str
    event_col: str


class SurvivalModel(Protocol):
    def fit(self, df: pd.DataFrame, ctx: FitContext) -> None: ...

    def predict_survival(self, df: pd.DataFrame, times: np.ndarray) -> np.ndarray: ...

    def predict_risk(self, df: pd.DataFrame, horizon: int) -> np.ndarray: ...


def model_info(name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    return {"name": name, "params": params}


