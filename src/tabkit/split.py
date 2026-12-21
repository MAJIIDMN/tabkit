"""Split stage: train / calibration / test slices, plus the leakage guard."""

from __future__ import annotations

import warnings

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.model_selection import train_test_split

from tabkit.core.registry import SPLITS
from tabkit.core.schema import DataSchema, Split


class LeakageError(ValueError):
    """The split would let the model see the future of the rows it is evaluated on."""


class Fractions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    calibration: float = Field(0.15, ge=0, lt=1, description="Share of rows for calibration.")
    test: float = Field(0.25, gt=0, lt=1, description="Share of rows for the final test.")

    @model_validator(mode="after")
    def _room_for_train(self) -> Fractions:
        if self.calibration + self.test >= 0.9:
            raise ValueError("calibration + test must leave at least 10% for training")
        return self


def check_temporal_order(split: Split, time: str) -> None:
    """Raise LeakageError unless train < calibration < test in time, with no overlap."""
    parts = [("train", split.train), ("calibration", split.calibration), ("test", split.test)]
    parts = [(name, frame) for name, frame in parts if len(frame)]
    for (a, fa), (b, fb) in zip(parts, parts[1:], strict=False):
        if fa[time].max() >= fb[time].min():
            raise LeakageError(
                f"{a} slice ends at {fa[time].max()} but {b} starts at {fb[time].min()}: "
                "rows from the future would leak into fitting"
            )


class TemporalHoldout:
    """Cut the time-sorted rows at two timestamps: oldest -> train, middle -> calibration, newest -> test."""

    respects_time = True

    def __init__(self, params: Fractions):
        self.params = params

    def split(self, frame: pd.DataFrame, schema: DataSchema) -> Split:
        if not schema.time:
            raise ValueError("temporal_holdout needs schema.time")
        times = frame[schema.time].sort_values(kind="stable").to_numpy()
        n = len(times)
        cut_test = times[int(n * (1 - self.params.test))]
        cut_cal = times[int(n * (1 - self.params.test - self.params.calibration))]
        t = frame[schema.time]
        # Cutting at a timestamp (not a row index) keeps rows that share a timestamp together.
        split = Split(
            train=frame[t < cut_cal],
            calibration=frame[(t >= cut_cal) & (t < cut_test)],
            test=frame[t >= cut_test],
        )
        for name, part in [("train", split.train), ("test", split.test)]:
            if part[schema.target].nunique() < 2:
                raise ValueError(f"{name} slice has a single class; use more data or other cuts")
        check_temporal_order(split, schema.time)
        return split


@SPLITS.register("temporal_holdout", Fractions)
def temporal_holdout(params: Fractions) -> TemporalHoldout:
    """Oldest rows train, the next slice calibrates, the newest rows test."""
    return TemporalHoldout(params)


class RandomParams(Fractions):
    seed: int = 0
    stratify: bool = True
    allow_leakage: bool = Field(
        False, description="Permit a random split although the schema declares a time column."
    )


class RandomSplit:
    respects_time = False

    def __init__(self, params: RandomParams):
        self.params = params

    def split(self, frame: pd.DataFrame, schema: DataSchema) -> Split:
        p = self.params
        if schema.time:
            msg = (
                f"random split on data with a time column ({schema.time!r}) mixes future rows into "
                "training and inflates every metric"
            )
            if not p.allow_leakage:
                raise LeakageError(msg + "; use temporal_holdout or set allow_leakage: true")
            warnings.warn(msg, stacklevel=2)
        strat = frame[schema.target] if p.stratify else None
        rest, test = train_test_split(frame, test_size=p.test, random_state=p.seed, stratify=strat)
        calibration = rest.iloc[:0]
        if p.calibration > 0:
            share = p.calibration / (1 - p.test)
            strat = rest[schema.target] if p.stratify else None
            rest, calibration = train_test_split(
                rest, test_size=share, random_state=p.seed, stratify=strat
            )
        notes = ["random split: rows are not ordered in time"] if schema.time else []
        return Split(train=rest, calibration=calibration, test=test, notes=notes)


@SPLITS.register("random", RandomParams)
def random_split(params: RandomParams) -> RandomSplit:
    """Stratified random split; refused when the schema has a time column unless allow_leakage."""
    return RandomSplit(params)
