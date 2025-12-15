from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass(frozen=True)
class MetaConfig:
    experiment: str
    config_version: int
    # These are typically filled by the factory at runtime
    config_hash: Optional[str] = None
    created_utc: Optional[str] = None


@dataclass(frozen=True)
class ProvenanceConfig:
    # These fields are filled at runtime; they may be null in the YAML
    git_commit: Optional[str] = None
    git_dirty: Optional[bool] = None
    data_fingerprint: Optional[str] = None
    split_fingerprint: Optional[str] = None


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    subset: str
    data_dir: str


@dataclass(frozen=True)
class LabelConfig:
    time_col: str
    event_col: str


@dataclass(frozen=True)
class SplitConfig:
    path: str
    id: Optional[str] = None
    hash: Optional[str] = None


@dataclass(frozen=True)
class FeaturesConfig:
    tier: int
    scale: str
    # Optional explicit feature column list for transparency
    cols: Optional[List[str]] = None


@dataclass(frozen=True)
class CensorConfig:
    mode: str
    level: Optional[str] = None
    policy: Optional[str] = None
    fraction: Optional[float] = None
    random_seed: Optional[int] = None


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params: Dict[str, Any]


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    epochs: int
    batch_size: int
    lr: float


@dataclass(frozen=True)
class TimeGridConfig:
    start: int
    stop: int
    step: int


@dataclass(frozen=True)
class EvalConfig:
    time_grid: TimeGridConfig
    metrics: Optional[List[str]] = None


@dataclass(frozen=True)
class MlflowConfig:
    experiment: str
    tags: Dict[str, str]


@dataclass(frozen=True)
class OutputConfig:
    results_dir: str
    run_tag: str


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: DatasetConfig
    label: LabelConfig
    split: SplitConfig
    features: FeaturesConfig
    censor: CensorConfig
    model: ModelConfig
    train: TrainConfig
    eval: EvalConfig
    output: OutputConfig
    meta: Optional[MetaConfig] = None
    provenance: Optional[ProvenanceConfig] = None
    mlflow: Optional[MlflowConfig] = None


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML config into a typed ExperimentConfig."""
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))

    tg = data["eval"]["time_grid"]

    meta = data.get("meta")
    prov = data.get("provenance")
    mlf = data.get("mlflow")

    cfg = ExperimentConfig(
        dataset=DatasetConfig(**data["dataset"]),
        label=LabelConfig(**data["label"]),
        split=SplitConfig(**data["split"]),
        features=FeaturesConfig(**data["features"]),
        censor=CensorConfig(**data["censor"]),
        model=ModelConfig(**data["model"]),
        train=TrainConfig(**data["train"]),
        eval=EvalConfig(time_grid=TimeGridConfig(**tg), metrics=data["eval"].get("metrics")),
        output=OutputConfig(**data["output"]),
        meta=MetaConfig(**meta) if meta is not None else None,
        provenance=ProvenanceConfig(**prov) if prov is not None else None,
        mlflow=MlflowConfig(**mlf) if mlf is not None else None,
    )
    return cfg


