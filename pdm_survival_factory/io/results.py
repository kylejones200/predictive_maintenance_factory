from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from pdm_survival_factory.io.hashing import try_git_sha


RESULTS_FILE = "results.parquet"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_run_artifacts(run_dir: Path, artifacts: Dict[str, Any]) -> None:
    ensure_dir(run_dir)
    out = run_dir / "artifacts.json"
    out.write_text(json.dumps(artifacts, indent=2, sort_keys=True), encoding="utf-8")


def append_results_row(results_dir: str | Path, row: Dict[str, Any]) -> Path:
    rdir = ensure_dir(results_dir)
    out = rdir / RESULTS_FILE
    df_new = pd.DataFrame([row])

    if out.exists():
        df_old = pd.read_parquet(out)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new

    df_all.to_parquet(out, index=False)
    return out


def build_base_row(
    run_id: str,
    repo_root: str | Path,
    dataset: str,
    subset: str,
    split_name: str,
    feature_tier: int,
    censor_mode: str,
    censor_level: Optional[str],
    model_name: str,
    model_params: Dict[str, Any],
    seed: int,
    n_train_engines: int,
    n_valid_engines: int,
    n_test_engines: int,
    run_tag: str,
    config_hash: Optional[str],
    split_hash: Optional[str],
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "timestamp_utc": utc_now_iso(),
        "git_sha": try_git_sha(repo_root),
        "dataset": dataset,
        "subset": subset,
        "split_name": split_name,
        "feature_tier": int(feature_tier),
        "censor_mode": censor_mode,
        "censor_level": censor_level,
        "model_name": model_name,
        "model_params_json": json.dumps(model_params, sort_keys=True),
        "seed": int(seed),
        "n_train_engines": int(n_train_engines),
        "n_valid_engines": int(n_valid_engines),
        "n_test_engines": int(n_test_engines),
        "run_tag": run_tag,
        "config_hash": config_hash,
        "split_hash": split_hash,
        "c_index": None,
        "ibs": None,
        "notes": None,
    }


