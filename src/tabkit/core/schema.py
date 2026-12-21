"""Declared shape of a tabular dataset, from the `schema:` block of a config."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DataSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str = Field(description="Binary label column (0/1 or bool).")
    time: str | None = Field(None, description="Event time; enables temporal splits and windows.")
    entity: str | None = Field(None, description="Card, customer or device id for window features.")
    id: str | None = Field(None, description="Row id, kept out of the features.")
    numeric: list[str] = Field(default_factory=list)
    categorical: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _distinct(self) -> DataSchema:
        cols = [self.target, self.time, self.entity, self.id, *self.numeric, *self.categorical]
        named = [c for c in cols if c]
        dupes = sorted({c for c in named if named.count(c) > 1})
        if dupes:
            raise ValueError(f"schema lists these columns more than once: {dupes}")
        if not self.numeric and not self.categorical:
            raise ValueError("schema needs at least one numeric or categorical feature")
        return self

    @property
    def required(self) -> list[str]:
        cols = [self.target, self.time, self.entity, self.id, *self.numeric, *self.categorical]
        return [c for c in cols if c]


@dataclass
class Features:
    """A frame plus the columns the model may use."""

    frame: pd.DataFrame
    numeric: list[str]
    categorical: list[str]

    @property
    def columns(self) -> list[str]:
        return [*self.categorical, *self.numeric]


@dataclass
class Split:
    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    notes: list[str] = field(default_factory=list)

    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "calibration": len(self.calibration),
            "test": len(self.test),
        }
