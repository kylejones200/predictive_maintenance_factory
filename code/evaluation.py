
"""
Evaluation helpers for ordinal health-state prediction models.

Metrics and patterns come directly from the turbofan ensemble examples:
accuracy over health states and MAE over the ordinal labels.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, mean_absolute_error


def evaluate_ordinal_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute accuracy and MAE for ordered health-state predictions.
    """
    acc = float(accuracy_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"accuracy": acc, "mae": mae}


__all__ = ["evaluate_ordinal_predictions"]


