"""Stage contracts. Implementations register in `tabkit.core.registry` and are picked by name."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from tabkit.core.schema import DataSchema, Features, Split


class Dataset(Protocol):
    def load(self) -> pd.DataFrame: ...


class Featurizer(Protocol):
    def transform(self, frame: pd.DataFrame, schema: DataSchema) -> Features:
        """Add columns computed only from information available at each row's time."""
        ...


class Splitter(Protocol):
    respects_time: bool

    def split(self, frame: pd.DataFrame, schema: DataSchema) -> Split: ...


class CrossValidator(Protocol):
    respects_time: bool

    def folds(self, frame: pd.DataFrame, schema: DataSchema) -> list[Split]:
        """Train / calibration / test slices for every fold, in order."""
        ...


class Imbalance(Protocol):
    def weights(self, y: np.ndarray) -> np.ndarray | None:
        """Per-row training weights (0 drops the row), or None for unweighted fitting."""
        ...


class Model(Protocol):
    def fit(
        self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> Model: ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Positive-class score in [0, 1], shape (n,)."""
        ...


class Calibrator(Protocol):
    def fit(self, scores: np.ndarray, y: np.ndarray) -> Calibrator: ...

    def transform(self, scores: np.ndarray) -> np.ndarray: ...


class ThresholdRule(Protocol):
    def fit(self, scores: np.ndarray, y: np.ndarray, frame: pd.DataFrame) -> ThresholdRule:
        """Choose the rule's parameters on the calibration slice."""
        ...

    def decide(self, scores: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
        """Boolean flags (True = act, e.g. review or block)."""
        ...

    def describe(self) -> str: ...


class Explainer(Protocol):
    def explain(
        self, model: Model, frame: pd.DataFrame, y: np.ndarray, columns: list[str]
    ) -> dict | None:
        """Feature importance on held-out rows: {"method", "importance": [...], "rows"?}."""
        ...
