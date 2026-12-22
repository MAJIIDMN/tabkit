"""Dataset stage implementations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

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


class OpenMLParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None
    data_id: int | None = None
    version: int | str = Field("active", description="Dataset version when picking by name.")
    positive: str = Field(description="Label of the positive class, e.g. 'bad' for credit-g.")
    target: str | None = Field(None, description="Target column; default the dataset's own.")
    cache: Path = Field(Path("data/openml"), description="Download cache (ignored by git).")

    @model_validator(mode="after")
    def _one_key(self) -> OpenMLParams:
        if (self.name is None) == (self.data_id is None):
            raise ValueError("openml needs exactly one of name or data_id")
        return self


class OpenMLDataset:
    """Downloads once into the cache, then reads offline."""

    def __init__(self, params: OpenMLParams):
        self.params = params

    def load(self) -> pd.DataFrame:
        from sklearn import datasets

        p = self.params
        key = (
            {"data_id": p.data_id}
            if p.data_id is not None
            else {"name": p.name, "version": p.version}
        )
        bunch = datasets.fetch_openml(**key, as_frame=True, parser="auto", data_home=str(p.cache))
        frame = bunch.frame.copy()
        target = p.target or bunch.target_names[0]
        labels = frame[target].astype(str)
        if p.positive not in set(labels):
            raise ValueError(
                f"positive label {p.positive!r} is not in {target!r}: {sorted(set(labels))[:10]}"
            )
        frame[target] = (labels == p.positive).astype(int)
        for col in frame.columns:
            if isinstance(frame[col].dtype, pd.CategoricalDtype):
                frame[col] = frame[col].astype(object)
        return frame


@DATASETS.register("openml", OpenMLParams)
def openml_dataset(params: OpenMLParams) -> OpenMLDataset:
    """OpenML dataset by name or id (network on first use), target mapped to 1 = `positive`."""
    return OpenMLDataset(params)
