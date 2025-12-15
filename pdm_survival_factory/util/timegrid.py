from __future__ import annotations

import numpy as np


def make_time_grid(start: int, stop: int, step: int) -> np.ndarray:
    """Return an inclusive time grid."""
    if step <= 0:
        raise ValueError("step must be > 0")
    if stop < start:
        raise ValueError("stop must be >= start")
    grid = np.arange(start, stop + 1, step, dtype=int)
    return grid


