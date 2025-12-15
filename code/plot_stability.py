
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_stability(results_path: Path, out_path: Path, metric: str = "c_index") -> None:
    df = pd.read_parquet(results_path)

    # Aggregate mean/std per model and tier across seeds/hparams
    g = df.groupby(["model_name", "feature_tier"])[metric].agg(["mean", "std"]).reset_index()
    models = g["model_name"].unique()
    tiers = sorted(g["feature_tier"].unique())

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(6, 3))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.5)
    ax.xaxis.grid(False)

    colors = {
        "coxph": "#333333",
        "deepsurv": "#555555",
        "loghaz": "#777777",
    }

    for m in models:
        sub = g[g["model_name"] == m].sort_values("feature_tier")
        ax.errorbar(
            sub["feature_tier"],
            sub["mean"],
            yerr=sub["std"],
            fmt="-o",
            color=colors.get(m, "#333333"),
            linewidth=1.0,
            capsize=2,
        )
        last = sub.iloc[-1]
        ax.text(
            last["feature_tier"] + 0.05,
            last["mean"],
            m,
            fontsize=8,
            va="center",
            color=colors.get(m, "#333333"),
        )

    title_metric = "C-index" if metric == "c_index" else metric
    ax.set_title(f"{title_metric} stability vs. feature tier (FD003 sweep)", fontsize=10)
    ax.set_xticks(tiers)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    results = root / "results" / "sweeps" / "fd003_sweep" / "results.parquet"
    if not results.exists():
        raise SystemExit(f"Results not found at {results}")

    # C-index stability
    plot_metric_stability(results, root / "figures" / "stability_cindex_by_tier.png", metric="c_index")
    # IBS stability
    plot_metric_stability(results, root / "figures" / "stability_ibs_by_tier.png", metric="ibs")


