
"""
Minimal plotting helper to visualize the ordinal ensemble pipeline results.

This is not meant to be a full dashboard; it just produces one small figure
summarizing accuracy / MAE for the FD003 ordinal ensemble.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from code.ordinal_models import run_fd003_ordinal_ensemble


def plot_fd003_ordinal_summary(
    data_dir: Path | str = "CMAPSS",
    out_path: Path | str = "figures/fd003_ordinal_summary.png",
) -> None:
    metrics = run_fd003_ordinal_ensemble(data_dir=data_dir)

    # Minimalist bar plot with accuracy and MAE
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(4, 3))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.5)
    ax.xaxis.grid(False)

    names = ["accuracy", "mae"]
    vals = [metrics["accuracy"], metrics["mae"]]
    colors = ["#333333", "#777777"]

    ax.bar(names, vals, color=colors)
    ax.set_title("FD003 ordinal ensemble (accuracy / MAE)", fontsize=10)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    plot_fd003_ordinal_summary(data_dir=root / "CMAPSS", out_path=root / "figures" / "fd003_ordinal_summary.png")


