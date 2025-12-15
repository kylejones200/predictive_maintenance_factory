from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from pdm_survival_factory.config import ExperimentConfig, load_config
from pdm_survival_factory.data.censor import apply_censor
from pdm_survival_factory.data.features import FeatureSpec, build_features
from pdm_survival_factory.data.splits import apply_split, load_split
from pdm_survival_factory.eval.metrics import eval_survival
from pdm_survival_factory.io.hashing import sha256_bytes, sha256_file
from pdm_survival_factory.io.results import append_results_row, build_base_row, write_run_artifacts
from pdm_survival_factory.models.base import FitContext
from pdm_survival_factory.util.seed import set_seed
from pdm_survival_factory.util.timegrid import make_time_grid


def _load_cmapps(cfg: ExperimentConfig) -> pd.DataFrame:
    from pdm_survival_factory.data.cmapps import load_cmapps_fd003

    if cfg.dataset.subset != "FD003":
        raise ValueError("Only FD003 is wired")
    df = load_cmapps_fd003(cfg.dataset.data_dir, cfg.label.time_col, cfg.label.event_col)
    return df


def _make_model(name: str, params: dict):
    if name == "coxph":
        from pdm_survival_factory.models.coxph_lifelines import CoxPHLifelines

        return CoxPHLifelines(params=params)
    if name == "loghaz":
        from pdm_survival_factory.models.loghaz_pycox import LogisticHazardPycox

        return LogisticHazardPycox(params=params)
    if name == "deepsurv":
        from pdm_survival_factory.models.deepsurv_pycox import DeepSurvPycox

        return DeepSurvPycox(params=params)
    raise ValueError("model.name must be coxph, loghaz, or deepsurv")


def _compute_config_hash(config_path: str) -> str:
    p = Path(config_path)
    raw = p.read_bytes()
    return sha256_bytes([raw])


def _compute_split_hash(split_path: str) -> str:
    return sha256_file(split_path)


def run_experiment(config_path: str) -> Path:
    cfg = load_config(config_path)
    set_seed(cfg.train.seed)

    # Compute stable hashes for config and split
    config_hash = _compute_config_hash(config_path)
    split_hash = _compute_split_hash(cfg.split.path)

    df = _load_cmapps(cfg)

    df = apply_censor(
        df=df,
        time_col=cfg.label.time_col,
        event_col=cfg.label.event_col,
        mode=cfg.censor.mode,
        level=cfg.censor.level,
        seed=cfg.train.seed,
    )

    split = load_split(cfg.split.path)
    train, valid, test = apply_split(df, split)

    train, valid, test, feature_cols = build_features(
        train=train,
        valid=valid,
        test=test,
        spec=FeatureSpec(tier=cfg.features.tier, scale=cfg.features.scale),
    )

    model = _make_model(cfg.model.name, cfg.model.params)

    ctx = FitContext(feature_cols=feature_cols, time_col=cfg.label.time_col, event_col=cfg.label.event_col)
    model.fit(train, ctx)

    grid = make_time_grid(cfg.eval.time_grid.start, cfg.eval.time_grid.stop, cfg.eval.time_grid.step)
    horizon = int(grid[len(grid) // 2])

    surv = model.predict_survival(test, grid)
    risk = model.predict_risk(test, horizon=horizon)

    metrics = eval_survival(
        df=test,
        time_col=cfg.label.time_col,
        event_col=cfg.label.event_col,
        grid=grid,
        risk_at_h=risk,
        surv_on_grid=surv,
    )

    run_id = str(uuid.uuid4())
    repo_root = Path(__file__).resolve().parents[1]
    row = build_base_row(
        run_id=run_id,
        repo_root=repo_root,
        dataset=cfg.dataset.name,
        subset=cfg.dataset.subset,
        split_name=split.name,
        feature_tier=cfg.features.tier,
        censor_mode=cfg.censor.mode,
        censor_level=cfg.censor.level,
        model_name=cfg.model.name,
        model_params=cfg.model.params,
        seed=cfg.train.seed,
        n_train_engines=int(train["engine_id"].nunique()),
        n_valid_engines=int(valid["engine_id"].nunique()),
        n_test_engines=int(test["engine_id"].nunique()),
        run_tag=cfg.output.run_tag,
        config_hash=config_hash,
        split_hash=split_hash,
    )
    row["c_index"] = float(metrics["c_index"])
    row["ibs"] = float(metrics["ibs"])

    results_dir = Path(cfg.output.results_dir)
    runs_dir = results_dir / "runs" / run_id
    artifacts: Dict[str, Any] = {
        "config_path": str(config_path),
        "time_grid": grid.tolist(),
        "horizon": int(horizon),
        "metrics": metrics,
        "feature_cols": feature_cols,
        "config_hash": config_hash,
        "split_hash": split_hash,
    }
    write_run_artifacts(runs_dir, artifacts)

    out = append_results_row(results_dir, row)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pdm_survival_factory")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--config", required=True)

    args = p.parse_args(argv)

    if args.cmd == "run":
        run_experiment(args.config)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


