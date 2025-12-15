from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import mlflow
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.ordinal_models import load_fd003_ordinal  # type: ignore
from code.model_training import train_ordinal_ensemble  # type: ignore
from code.evaluation import evaluate_ordinal_predictions  # type: ignore


def load_yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def config_hash(cfg: Dict[str, Any]) -> str:
    import hashlib

    h = hashlib.sha256(stable_json(cfg).encode("utf-8")).hexdigest()
    return h[:12]


def _set_by_path(cfg: Dict[str, Any], path: str, value: Any) -> Dict[str, Any]:
    parts = path.split(".")
    node: Dict[str, Any] = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value
    return cfg


def expand_sweep(sweep: Dict[str, Any]) -> List[Dict[str, Any]]:
    base = sweep["base"]
    grid = sweep["grid"]

    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    expanded: List[Dict[str, Any]] = []

    def rec(i: int, cur: Dict[str, Any]) -> None:
        if i == len(keys):
            expanded.append(cur)
            return
        k = keys[i]
        for v in values[i]:
            nxt = json.loads(stable_json(cur))
            _set_by_path(nxt, k, v)
            rec(i + 1, nxt)

    rec(0, base)
    return expanded


def your_train_eval(cfg: Dict[str, Any]) -> Dict[str, float]:
    """
    Run one FD003 ordinal ensemble experiment based on a resolved config dict.

    Returns accuracy, MAE, and runtime.
    """
    dataset = cfg["dataset"]
    features_cfg = cfg["features"]
    train_cfg = cfg["train"]

    if dataset["subset"] != "FD003":
        raise ValueError("run_ordinal_sweep currently only supports FD003.")

    sensors = features_cfg.get("sensors") or None
    df, sensor_cols = load_fd003_ordinal(data_dir=dataset["data_dir"], sensors=sensors)

    X = df[sensor_cols]
    y = df["HealthState"].astype(int)

    seed = int(train_cfg["seed"])
    test_size = float(train_cfg.get("test_size", 0.2))
    shuffle = bool(train_cfg.get("shuffle", False))

    t0 = time.time()
    models, splits = train_ordinal_ensemble(
        X,
        y,
        test_size=test_size,
        shuffle=shuffle,
        random_state=seed,
    )
    X_test = splits["X_test"]
    y_test = splits["y_test"].to_numpy()

    y_pred = models.predict_avg(X_test)
    metrics = evaluate_ordinal_predictions(y_test, y_pred)
    runtime_sec = float(time.time() - t0)

    return {
        "accuracy": float(metrics["accuracy"]),
        "mae": float(metrics["mae"]),
        "runtime_sec": runtime_sec,
    }


def run_one(cfg: Dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg["meta"] = cfg.get("meta", {})
    cfg["meta"]["config_hash"] = config_hash(cfg)

    ml = cfg.get("mlflow", {})
    exp = ml.get("experiment", "pdm_fd003_ordinal")
    tracking = ml.get("tracking_uri", f"file:{(out_dir / 'mlruns').resolve()}")

    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment(exp)

    run_name = cfg.get("output", {}).get("run_tag", cfg["meta"]["config_hash"])

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("config_hash", cfg["meta"]["config_hash"])
        mlflow.log_dict(cfg, "config_resolved.yaml")

        mlflow.log_param("model_name", cfg["model"]["name"])
        mlflow.log_param("seed", cfg["train"]["seed"])

        metrics = your_train_eval(cfg)

        for k, v in metrics.items():
            mlflow.log_metric(k, float(v))

        row = {
            "run_id": run.info.run_id,
            "config_hash": cfg["meta"]["config_hash"],
            "model_name": cfg["model"]["name"],
            "seed": cfg["train"]["seed"],
            **metrics,
            "run_tag": run_name,
        }

        p = out_dir / "rows" / f"{uuid.uuid4().hex}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(row, sort_keys=True), encoding="utf-8")
        return p


def merge_rows(out_dir: Path, parquet_path: Path) -> None:
    rows_dir = out_dir / "rows"
    files = sorted(rows_dir.glob("*.json"))
    if not files:
        return
    data = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    df = pd.DataFrame(data)
    df.to_parquet(parquet_path, index=False)


def main() -> None:
    """
    Generic ordinal sweep runner.

    Usage:
        python scripts/run_ordinal_sweep.py configs/fd003_ordinal_sweep.yaml
    """
    if len(sys.argv) != 2:
        print("Usage: python scripts/run_ordinal_sweep.py CONFIG_SWEEP_YAML")
        raise SystemExit(1)

    sweep_path = Path(sys.argv[1])
    sweep = load_yaml(sweep_path)

    out_dir = Path("results") / "sweeps" / sweep_path.stem
    configs = expand_sweep(sweep)

    n_jobs = int(os.environ.get("N_JOBS", max(os.cpu_count() - 1, 1)))
    Parallel(n_jobs=n_jobs, prefer="processes")(delayed(run_one)(cfg, out_dir) for cfg in configs)

    merge_rows(out_dir, out_dir / "results.parquet")


if __name__ == "__main__":
    main()


