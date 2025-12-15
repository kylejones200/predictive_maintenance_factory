
from pathlib import Path

import pandas as pd


def summarize_models(results_path: Path) -> pd.DataFrame:
    """
    Small helper to summarize model performance from a sweep results parquet.
    """
    df = pd.read_parquet(results_path)
    summary = (
        df.groupby(["model_name", "feature_tier"])[["c_index", "ibs", "runtime_sec"]]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values(["model_name", "feature_tier"])
    )
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    results = root / "results" / "sweeps" / "fd003_sweep" / "results.parquet"
    if not results.exists():
        raise SystemExit(f"Results not found at {results}")
    print(summarize_models(results))


