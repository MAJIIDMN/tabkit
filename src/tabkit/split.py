"""Split and cv stages: train / calibration / test slices, plus the leakage guard."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    RepeatedStratifiedKFold,
    train_test_split,
)

from tabkit.core.registry import CV, SPLITS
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


def refuse_shuffle_on_time(schema: DataSchema, allow_leakage: bool, instead: str) -> list[str]:
    """Raise LeakageError for a shuffled split on time-stamped data, or warn when opted in."""
    if not schema.time:
        return []
    msg = (
        f"a shuffled split on data with a time column ({schema.time!r}) mixes future rows into "
        "training and inflates every metric"
    )
    if not allow_leakage:
        raise LeakageError(f"{msg}; use {instead} or set allow_leakage: true")
    warnings.warn(msg, stacklevel=3)
    return ["shuffled split: rows are not ordered in time"]


def _require_both_classes(split: Split, target: str, label: str) -> None:
    for name, part in [("train", split.train), ("test", split.test)]:
        if part[target].nunique() < 2:
            raise ValueError(f"{label}{name} slice has a single class; use more data or other cuts")


def _time_cut(times: np.ndarray, share: float) -> object:
    """Timestamp below which `share` of the sorted times fall."""
    return times[min(int(len(times) * share), len(times) - 1)]


class TemporalHoldout:
    """Cut the time-sorted rows at two timestamps: oldest -> train, middle -> calibration, newest -> test."""

    respects_time = True

    def __init__(self, params: Fractions):
        self.params = params

    def split(self, frame: pd.DataFrame, schema: DataSchema) -> Split:
        if not schema.time:
            raise ValueError("temporal_holdout needs schema.time")
        times = frame[schema.time].sort_values(kind="stable").to_numpy()
        cut_test = _time_cut(times, 1 - self.params.test)
        cut_cal = _time_cut(times, 1 - self.params.test - self.params.calibration)
        t = frame[schema.time]
        # Cutting at a timestamp (not a row index) keeps rows that share a timestamp together.
        split = Split(
            train=frame[t < cut_cal],
            calibration=frame[(t >= cut_cal) & (t < cut_test)],
            test=frame[t >= cut_test],
        )
        _require_both_classes(split, schema.target, "")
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
        notes = refuse_shuffle_on_time(schema, p.allow_leakage, "temporal_holdout")
        strat = frame[schema.target] if p.stratify else None
        rest, test = train_test_split(frame, test_size=p.test, random_state=p.seed, stratify=strat)
        calibration = rest.iloc[:0]
        if p.calibration > 0:
            share = p.calibration / (1 - p.test)
            strat = rest[schema.target] if p.stratify else None
            rest, calibration = train_test_split(
                rest, test_size=share, random_state=p.seed, stratify=strat
            )
        return Split(train=rest, calibration=calibration, test=test, notes=notes)


@SPLITS.register("random", RandomParams)
def random_split(params: RandomParams) -> RandomSplit:
    """Stratified random split; refused when the schema has a time column unless allow_leakage."""
    return RandomSplit(params)


class RollingParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    folds: int = Field(3, ge=1, le=10)
    test: float = Field(0.15, gt=0, lt=1, description="Share of rows in each fold's test window.")
    calibration: float = Field(0.1, ge=0, lt=1, description="Share of rows just before each test.")

    @model_validator(mode="after")
    def _room_for_train(self) -> RollingParams:
        if self.folds * self.test + self.calibration >= 0.9:
            raise ValueError("folds * test + calibration must leave at least 10% for training")
        return self


class RollingOrigin:
    """Expanding window: each fold trains on everything before its calibration and test windows."""

    respects_time = True

    def __init__(self, params: RollingParams):
        self.params = params

    def folds(self, frame: pd.DataFrame, schema: DataSchema) -> list[Split]:
        if not schema.time:
            raise ValueError("rolling_origin needs schema.time")
        p, t = self.params, frame[schema.time]
        times = t.sort_values(kind="stable").to_numpy()
        out = []
        for k in range(p.folds):
            start = 1 - (p.folds - k) * p.test
            cal_cut, test_cut = _time_cut(times, start - p.calibration), _time_cut(times, start)
            in_test = t >= test_cut
            if k < p.folds - 1:
                in_test &= t < _time_cut(times, start + p.test)
            fold = Split(
                train=frame[t < cal_cut],
                calibration=frame[(t >= cal_cut) & (t < test_cut)],
                test=frame[in_test],
                notes=[f"fold {k + 1}/{p.folds}"],
            )
            _require_both_classes(fold, schema.target, f"fold {k + 1}/{p.folds} ")
            check_temporal_order(fold, schema.time)
            out.append(fold)
        return out


@CV.register("rolling_origin", RollingParams)
def rolling_origin(params: RollingParams) -> RollingOrigin:
    """Expanding-window folds whose test windows move forward in time; the default for time data."""
    return RollingOrigin(params)


class ShuffledParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    folds: int = Field(5, ge=2, le=10)
    calibration: float = Field(0.15, ge=0, lt=0.5, description="Share of each training part.")
    seed: int = 0
    allow_leakage: bool = Field(
        False, description="Permit shuffled folds although the schema declares a time column."
    )


class GroupParams(ShuffledParams):
    group: str | None = Field(None, description="Group column; default schema.entity.")


class GroupKFoldCV:
    respects_time = False

    def __init__(self, params: GroupParams):
        self.params = params

    def folds(self, frame: pd.DataFrame, schema: DataSchema) -> list[Split]:
        p = self.params
        group = p.group or schema.entity
        if not group:
            raise ValueError("group_kfold needs a group param or schema.entity")
        notes = refuse_shuffle_on_time(schema, p.allow_leakage, "rolling_origin")
        groups = frame[group].to_numpy()
        kfold = GroupKFold(n_splits=p.folds)
        out = []
        for rest_idx, test_idx in kfold.split(frame, groups=groups):
            rest, calibration = frame.iloc[rest_idx], frame.iloc[rest_idx[:0]]
            if p.calibration > 0:
                inner = GroupShuffleSplit(1, test_size=p.calibration, random_state=p.seed)
                fit_idx, cal_idx = next(inner.split(rest, groups=groups[rest_idx]))
                rest, calibration = rest.iloc[fit_idx], rest.iloc[cal_idx]
            out.append(Split(rest, calibration, frame.iloc[test_idx], list(notes)))
        return out


@CV.register("group_kfold", GroupParams)
def group_kfold(params: GroupParams) -> GroupKFoldCV:
    """K folds that keep each group (default: entity) inside one slice; refused on time data."""
    return GroupKFoldCV(params)


class StratifiedParams(ShuffledParams):
    repeats: int = Field(1, ge=1, le=3, description="Reshuffled repetitions of the k folds.")


class StratifiedKFoldCV:
    respects_time = False

    def __init__(self, params: StratifiedParams):
        self.params = params

    def folds(self, frame: pd.DataFrame, schema: DataSchema) -> list[Split]:
        p = self.params
        notes = refuse_shuffle_on_time(schema, p.allow_leakage, "rolling_origin")
        y = frame[schema.target]
        kfold = RepeatedStratifiedKFold(n_splits=p.folds, n_repeats=p.repeats, random_state=p.seed)
        out = []
        for rest_idx, test_idx in kfold.split(frame, y):
            rest, calibration = frame.iloc[rest_idx], frame.iloc[rest_idx[:0]]
            if p.calibration > 0:
                rest, calibration = train_test_split(
                    rest, test_size=p.calibration, random_state=p.seed, stratify=y.iloc[rest_idx]
                )
            out.append(Split(rest, calibration, frame.iloc[test_idx], list(notes)))
        return out


@CV.register("stratified_kfold", StratifiedParams)
def stratified_kfold(params: StratifiedParams) -> StratifiedKFoldCV:
    """Class-stratified k folds, repeated up to 3 times; refused on time data."""
    return StratifiedKFoldCV(params)
