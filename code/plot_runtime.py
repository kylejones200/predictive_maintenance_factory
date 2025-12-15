
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_runtime_by_model_and_tier(results_path: Path, out_path: Path) -> None:
    df = pd.read_parquet(results_path)

    if "runtime_sec" not in df.columns:
        raise SystemExit(
            "Column 'runtime_sec' not found in results. "
            "Re-run the sweep with the updated 'scripts/run_sweep.py' to log runtimes."
        )

    df = df.dropna(subset=["runtime_sec"])

    # Aggregate mean runtime per model and feature tier
    grp = (
        df.groupby(["model_name", "feature_tier"])["runtime_sec"]
        .mean()
        .reset_index()
        .sort_values(["model_name", "feature_tier"])
    )

    models = grp["model_name"].unique()
    tiers = sorted(grp["feature_tier"].unique())

    # Minimalist Tufte-style plot
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(6, 3))

    # Remove top/right spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Light y-grid only
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.5)
    ax.xaxis.grid(False)

    # Colors: dark gray for lines, red accent for best
    colors = {
        "coxph": "#333333",
        "deepsurv": "#555555",
        "loghaz": "#777777",
    }

    for m in models:
        sub = grp[grp["model_name"] == m]
        ax.plot(
            sub["feature_tier"],
            sub["runtime_sec"],
            marker="o",
            linestyle="-",
            color=colors.get(m, "#333333"),
            label=m,
        )
        # Direct label at last point
        last = sub.iloc[-1]
        ax.text(
            last["feature_tier"] + 0.05,
            last["runtime_sec"],
            m,
            fontsize=8,
            va="center",
            color=colors.get(m, "#333333"),
        )

    ax.set_title("Runtime vs. feature tier (FD003 sweep)", fontsize=10)
    ax.set_xticks(tiers)

    # No explicit axis labels per style guide; rely on title and direct labels.

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    results = root / "results" / "sweeps" / "fd003_sweep" / "results.parquet"
    out = root / "figures" / "runtime_by_model_and_tier.png"
    if not results.exists():
        raise SystemExit(f"Results not found at {results}")
    plot_runtime_by_model_and_tier(results, out)


