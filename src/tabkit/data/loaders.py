"""Dataset stage implementations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from tabkit.core.registry import DATASETS
from tabkit.data.synthetic import make_transactions


class FileParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: Path


class FileDataset:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(
                f"{self.path} not found (for the toy set run `make data` or `tabkit data make-toy`)"
            )
        if self.path.suffix == ".parquet":
            return pd.read_parquet(self.path)
        return pd.read_csv(self.path)


@DATASETS.register("csv", FileParams)
def csv_dataset(params: FileParams) -> FileDataset:
    """CSV file, or Parquet when the path ends in .parquet (needs the `parquet` extra)."""
    return FileDataset(params.path)


class SyntheticParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_rows: int = Field(20_000, ge=100, le=200_000)
    n_entities: int = Field(800, ge=1)
    days: int = Field(180, ge=2)
    fraud_rate: float = 0.015
    start: str = "2024-01-01"
    seed: int = 0


class SyntheticDataset:
    def __init__(self, params: SyntheticParams):
        self.params = params

    def load(self) -> pd.DataFrame:
        return make_transactions(**self.params.model_dump())


@DATASETS.register("synthetic", SyntheticParams)
def synthetic_dataset(params: SyntheticParams) -> SyntheticDataset:
    """Seeded fraud-like transactions generated in memory."""
    return SyntheticDataset(params)
