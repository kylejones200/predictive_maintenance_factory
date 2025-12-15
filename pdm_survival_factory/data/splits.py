from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import pandas as pd


@dataclass(frozen=True)
class SplitDef:
    name: str
    dataset: str
    train_engine_ids: List[int]
    valid_engine_ids: List[int]
    test_engine_ids: List[int]


def load_split(path: str | Path) -> SplitDef:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return SplitDef(**data)


def assert_disjoint(split: SplitDef) -> None:
    a = set(split.train_engine_ids)
    b = set(split.valid_engine_ids)
    c = set(split.test_engine_ids)
    if a & b:
        raise ValueError("train and valid overlap")
    if a & c:
        raise ValueError("train and test overlap")
    if b & c:
        raise ValueError("valid and test overlap")


def subset_by_engine_ids(df: pd.DataFrame, engine_ids: Sequence[int]) -> pd.DataFrame:
    return df[df["engine_id"].isin(list(engine_ids))].copy()


def apply_split(df: pd.DataFrame, split: SplitDef) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assert_disjoint(split)
    train = subset_by_engine_ids(df, split.train_engine_ids)
    valid = subset_by_engine_ids(df, split.valid_engine_ids)
    test = subset_by_engine_ids(df, split.test_engine_ids)
    return train, valid, test


