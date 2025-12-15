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

# Ensure project root is on sys.path so pdm_survival_factory is importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pdm_survival_factory.data.cmapps import load_cmapps_fd003
from pdm_survival_factory.data.censor import apply_censor
from pdm_survival_factory.data.features import FeatureSpec, build_features
from pdm_survival_factory.data.splits import apply_split, load_split
from pdm_survival_factory.eval.metrics import eval_survival
from pdm_survival_factory.io.hashing import sha256_bytes, sha256_file
from pdm_survival_factory.models.base import FitContext
from pdm_survival_factory.models.coxph_lifelines import CoxPHLifelines
from pdm_survival_factory.models.loghaz_pycox import LogisticHazardPycox
from pdm_survival_factory.models.deepsurv_pycox import DeepSurvPycox
from pdm_survival_factory.util.seed import set_seed
from pdm_survival_factory.util.timegrid import make_time_grid


def load_yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def config_hash(cfg: Dict[str, Any]) -> str:
    import hashlib

    h = hashlib.sha256(stable_json(cfg).encode("utf-8")).hexdigest()
    return h[:12]


def _set_by_path(cfg: Dict[str, Any], path: str, value: Any) -> Dict[str, Any]:
    """Set a nested key given a dot-notation path like 'model.params.lr'."""
    parts = path.split(".")
    node: Dict[str, Any] = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value
    return cfg


def expand_sweep(sweep: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Expand a sweep spec with 'base' and 'grid' blocks into many point configs.

    The 'grid' keys are dot-notation paths into the base dict.
    """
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
            nxt = json.loads(stable_json(cur))  # deep copy via JSON
            _set_by_path(nxt, k, v)
            rec(i + 1, nxt)

    rec(0, base)
    return expanded


def _make_model(name: str, params: Dict[str, Any]):
    if name == "coxph":
        # Patch scipy.integrate.trapz for lifelines/scipy compatibility if needed
        try:
            import scipy.integrate as sp_int  # type: ignore
            if not hasattr(sp_int, "trapz"):
                from numpy import trapz as _np_trapz  # type: ignore

                sp_int.trapz = _np_trapz  # type: ignore[attr-defined]
        except Exception:
            pass
        # Filter params to only those supported by lifelines.CoxPHFitter
        allowed = {"penalizer", "l1_ratio", "robust", "strata", "baseline_estimation_method"}
        safe_params = {k: v for k, v in params.items() if k in allowed}
        return CoxPHLifelines(params=safe_params)
    if name == "loghaz":
        return LogisticHazardPycox(params=params)
    if name == "deepsurv":
        return DeepSurvPycox(params=params)
    raise ValueError(f"Unknown model.name {name!r}")


def your_train_eval(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run one training+evaluation pipeline given a resolved config dict.

    Returns metrics and identifiers; does not write global state.
    """
    # Basic required blocks
    dataset = cfg["dataset"]
    label = cfg["label"]
    split_cfg = cfg["split"]
    features_cfg = cfg["features"]
    censor_cfg = cfg["censor"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    eval_cfg = cfg["eval"]

    seed = int(train_cfg["seed"])
    set_seed(seed)

    # Hashes for identity
    cfg_h = config_hash(cfg)
    split_h = sha256_file(split_cfg["path"])

    # Load data (currently FD003-specific)
    if dataset["subset"] != "FD003":
        raise ValueError("Only FD003 is wired in run_sweep your_train_eval.")
    df = load_cmapps_fd003(dataset["data_dir"], label["time_col"], label["event_col"])

    # Censoring
    df = apply_censor(
        df=df,
        time_col=label["time_col"],
        event_col=label["event_col"],
        mode=censor_cfg["mode"],
        level=censor_cfg["level"],
        seed=censor_cfg.get("random_seed") or seed,
    )

    # Split
    split_def = load_split(split_cfg["path"])
    train, valid, test = apply_split(df, split_def)

    # Features
    feat_spec = FeatureSpec(tier=int(features_cfg["tier"]), scale=features_cfg["scale"])
    train, valid, test, feat_cols = build_features(train=train, valid=valid, test=test, spec=feat_spec)

    # Model
    model = _make_model(model_cfg["name"], model_cfg.get("params", {}))
    ctx = FitContext(feature_cols=feat_cols, time_col=label["time_col"], event_col=label["event_col"])
    model.fit(train, ctx)

    # Time grid and evaluation
    tg = eval_cfg["time_grid"]
    grid = make_time_grid(int(tg["start"]), int(tg["stop"]), int(tg["step"]))
    horizon = int(grid[len(grid) // 2])

    surv = model.predict_survival(test, grid)
    risk = model.predict_risk(test, horizon=horizon)

    metrics = eval_survival(
        df=test,
        time_col=label["time_col"],
        event_col=label["event_col"],
        grid=grid,
        risk_at_h=risk,
        surv_on_grid=surv,
    )

    row = {
        "run_id": uuid.uuid4().hex,
        "config_hash": cfg_h,
        "split_hash": split_h,
        "model_name": model_cfg["name"],
        "feature_tier": int(features_cfg["tier"]),
        "censor_mode": censor_cfg["mode"],
        "censor_level": censor_cfg.get("level"),
        "seed": seed,
        "c_index": float(metrics["c_index"]),
        "ibs": float(metrics["ibs"]),
        "run_tag": cfg.get("output", {}).get("run_tag", cfg_h),
    }
    return row


def run_one(cfg: Dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure meta block exists and attach config_hash
    cfg["meta"] = cfg.get("meta", {})
    cfg["meta"]["config_hash"] = config_hash(cfg)

    ml = cfg.get("mlflow", {})
    exp = ml.get("experiment", "pdm_fd003_local")
    tracking = ml.get("tracking_uri", f"file:{(out_dir / 'mlruns').resolve()}")

    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment(exp)

    run_name = cfg.get("output", {}).get("run_tag", cfg["meta"]["config_hash"])

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("config_hash", cfg["meta"]["config_hash"])
        mlflow.log_dict(cfg, "config_resolved.yaml")

        mlflow.log_param("model_name", cfg["model"]["name"])
        mlflow.log_param("feature_tier", cfg["features"]["tier"])
        mlflow.log_param("censor_mode", cfg["censor"]["mode"])
        mlflow.log_param("seed", cfg["train"]["seed"])

        t0 = time.time()
        metrics = your_train_eval(cfg)
        runtime_sec = float(time.time() - t0)

        mlflow.log_metric("c_index", float(metrics["c_index"]))
        mlflow.log_metric("ibs", float(metrics["ibs"]))
        mlflow.log_metric("runtime_sec", runtime_sec)

        row = {
            "run_id": run.info.run_id,
            "config_hash": cfg["meta"]["config_hash"],
            "model_name": cfg["model"]["name"],
            "feature_tier": cfg["features"]["tier"],
            "censor_mode": cfg["censor"]["mode"],
            "censor_level": cfg["censor"].get("level"),
            "seed": cfg["train"]["seed"],
            "c_index": metrics["c_index"],
            "ibs": metrics["ibs"],
            "runtime_sec": runtime_sec,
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
    Generic sweep runner.

    Usage:
        python scripts/run_sweep.py configs/fd003_sweep.yaml
    """
    import sys

    if len(sys.argv) != 2:
        print("Usage: python scripts/run_sweep.py CONFIG_SWEEP_YAML")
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


