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
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.ordinal_models import load_fd_ordinal  # type: ignore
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
    Run one ordinal experiment based on a resolved config dict.
    Supports transfer (train on one dataset, eval on another) and censoring.

    Returns accuracy, MAE, and runtime.
    """
    dataset = cfg["dataset"]
    features_cfg = cfg["features"]
    train_cfg = cfg["train"]
    model_cfg = cfg.get("model", {})
    labels_cfg = cfg.get("labels", {})
    censor_cfg = cfg.get("censor", {})

    # Transfer mode: train_subset and eval_subset
    train_subset = dataset.get("train_subset", dataset.get("subset", "FD003"))
    eval_subset = dataset.get("eval_subset", train_subset)
    is_transfer = train_subset != eval_subset

    sensors = features_cfg.get("sensors") or None

    # Map label policy names to RUL binning schemes
    policy = labels_cfg.get("policy", "default")
    if policy == "default":
        bins = (-1, 10, 30, 10_000)
        label_values = (2, 1, 0)
    elif policy == "early_warning":
        bins = (-1, 5, 25, 10_000)
        label_values = (2, 1, 0)
    elif policy == "late_warning":
        bins = (-1, 15, 40, 10_000)
        label_values = (2, 1, 0)
    else:
        raise ValueError(f"Unknown label policy {policy!r}")

    # Load training data
    df_train, sensor_cols = load_fd_ordinal(
        subset=train_subset,
        data_dir=dataset["data_dir"],
        sensors=sensors,
        bins=bins,
        label_values=label_values,
    )

    # Apply censoring if requested
    censor_mode = censor_cfg.get("mode")
    if censor_mode == "remove_early":
        # Remove high-RUL cycles (keep only cycles closer to failure)
        rul_threshold = censor_cfg.get("rul_threshold", 100)
        df_train = df_train[df_train["RUL"] <= rul_threshold].copy()
    elif censor_mode == "remove_late":
        # Remove low-RUL cycles (keep only cycles farther from failure)
        rul_threshold = censor_cfg.get("rul_threshold", 50)
        df_train = df_train[df_train["RUL"] >= rul_threshold].copy()

    X_train = df_train[sensor_cols]
    y_train = df_train["HealthState"].astype(int)

    seed = int(train_cfg["seed"])
    test_size = float(train_cfg.get("test_size", 0.2))
    shuffle = bool(train_cfg.get("shuffle", False))

    gbm_params = dict(model_cfg.get("params", {}) or {})

    # Derive a simple sensor subset label for analysis
    sensor_subset = "all" if sensors is None else "custom"

    model_name = model_cfg.get("name", "ordinal_ensemble")

    t0 = time.time()

    # If transfer, load eval dataset separately and use all of it as test
    if is_transfer:
        df_eval, _ = load_fd_ordinal(
            subset=eval_subset,
            data_dir=dataset["data_dir"],
            sensors=sensors,
            bins=bins,
            label_values=label_values,
        )
        X_test = df_eval[sensor_cols]
        y_test = df_eval["HealthState"].astype(int).to_numpy()

        # Train on full train_subset
        if model_name == "ordinal_ensemble":
            # Train both ordinal models on full training set
            from code.model_training import _require_mord, _require_lightgbm, OrdinalModels
            mord = _require_mord()
            lgb = _require_lightgbm()
            
            logit = mord.LogisticIT()
            logit.fit(X_train, y_train)
            
            num_round = gbm_params.get("num_boost_round", gbm_params.get("num_round", 100))
            learning_rate = gbm_params.get("learning_rate", 0.1)
            params = {
                "objective": "multiclass",
                "num_class": 3,
                "metric": "multi_logloss",
                "learning_rate": learning_rate,
                "verbose": -1,
            }
            train_set = lgb.Dataset(X_train, label=y_train)
            gbm_model = lgb.train(params, train_set, num_boost_round=num_round)
            
            models = OrdinalModels(logit=logit, gbm=gbm_model, n_classes=3)
            y_pred = models.predict_avg(X_test)
        elif model_name == "multiclass_rf":
            clf = RandomForestClassifier(n_estimators=200, random_state=seed)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
        else:
            raise ValueError(f"Unknown model.name {model_name!r}")
    else:
        # Standard in-domain split
        if model_name == "ordinal_ensemble":
            models, splits = train_ordinal_ensemble(
                X_train,
                y_train,
                test_size=test_size,
                shuffle=shuffle,
                random_state=seed,
                gbm_params=gbm_params,
            )
            X_test = splits["X_test"]
            y_test = splits["y_test"].to_numpy()
            y_pred = models.predict_avg(X_test)
        elif model_name == "multiclass_rf":
            from sklearn.model_selection import train_test_split
            X_train_split, X_test, y_train_split, y_test = train_test_split(
                X_train, y_train, shuffle=shuffle, test_size=test_size, random_state=seed
            )
            clf = RandomForestClassifier(n_estimators=200, random_state=seed)
            clf.fit(X_train_split, y_train_split)
            y_pred = clf.predict(X_test)
            y_test = y_test.to_numpy()
        else:
            raise ValueError(f"Unknown model.name {model_name!r}")

    metrics = evaluate_ordinal_predictions(y_test, y_pred)
    runtime_sec = float(time.time() - t0)

    # Confusion-based metrics: adjacent vs jump-2 errors
    diff = np.abs(y_test - y_pred)
    err_mask = diff > 0
    n_err = int(err_mask.sum())
    if n_err > 0:
        adj = float((diff == 1).sum()) / n_err
        jump2 = float((diff == 2).sum()) / n_err
    else:
        adj = 0.0
        jump2 = 0.0

    # Flatten key hyperparameters into the metrics dict for easier grouping
    out: Dict[str, float] = {
        "accuracy": float(metrics["accuracy"]),
        "mae": float(metrics["mae"]),
        "runtime_sec": runtime_sec,
        "adjacent_error_rate": adj,
        "jump2_error_rate": jump2,
        "train_test_size": test_size,
        "train_shuffle": float(shuffle),
        "num_boost_round": float(gbm_params.get("num_boost_round", gbm_params.get("num_round", 0)) or 0),
        "learning_rate": float(gbm_params.get("learning_rate", 0.0)),
    }
    # Store metadata
    out["sensor_subset"] = 0.0 if sensor_subset == "all" else 1.0
    out["label_policy"] = {"default": 0.0, "early_warning": 1.0, "late_warning": 2.0}[policy]
    
    fd_map = {"FD001": 1.0, "FD002": 2.0, "FD003": 3.0, "FD004": 4.0}
    out["train_dataset"] = fd_map.get(train_subset.upper(), 0.0)
    out["eval_dataset"] = fd_map.get(eval_subset.upper(), 0.0)
    out["is_transfer"] = float(is_transfer)
    
    # Censoring metadata
    out["censor_mode"] = {None: 0.0, "remove_early": 1.0, "remove_late": 2.0}.get(censor_mode, 0.0)
    out["censor_rul_threshold"] = float(censor_cfg.get("rul_threshold", 0.0))
    
    return out


def _censor_early_cycles(df: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """Remove early cycles from each engine, keeping only the last (1-fraction) of cycles."""
    result = []
    for unit, group in df.groupby("unit"):
        n = len(group)
        keep = max(1, int(n * (1 - fraction)))  # Keep at least 1 cycle
        if keep < n:
            result.append(group.iloc[-keep:])
        else:
            result.append(group)
    return pd.concat(result, ignore_index=True)


def _censor_late_cycles(df: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """Remove late cycles from each engine, keeping only the first (1-fraction) of cycles."""
    result = []
    for unit, group in df.groupby("unit"):
        n = len(group)
        keep = max(1, int(n * (1 - fraction)))  # Keep at least 1 cycle
        result.append(group.iloc[:keep])
    return pd.concat(result, ignore_index=True)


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


