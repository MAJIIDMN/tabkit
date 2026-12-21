"""Calibration stage: map raw scores to probabilities, fit on the calibration slice only."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from tabkit.core.registry import CALIBRATION, NoParams
from tabkit.models import _l2_strength

EPS = 1e-6


def _check(scores: np.ndarray, y: np.ndarray) -> None:
    if len(scores) == 0:
        raise ValueError("calibration needs a non-empty calibration slice (split.calibration > 0)")
    if len(np.unique(y)) < 2:
        raise ValueError("calibration slice has a single class; enlarge split.calibration")


class Identity:
    def fit(self, scores: np.ndarray, y: np.ndarray) -> Identity:
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(scores, dtype=float)


@CALIBRATION.register("none")
def no_calibration(params: NoParams) -> Identity:
    """Keep the model's scores."""
    return Identity()


class Sigmoid:
    """Platt scaling on the log-odds of the raw score."""

    def __init__(self) -> None:
        self.model = LogisticRegression(**_l2_strength(1e6))

    @staticmethod
    def _logit(scores: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(scores, dtype=float), EPS, 1 - EPS)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, scores: np.ndarray, y: np.ndarray) -> Sigmoid:
        _check(scores, y)
        self.model.fit(self._logit(scores), y)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._logit(scores))[:, 1]


@CALIBRATION.register("sigmoid")
def sigmoid(params: NoParams) -> Sigmoid:
    """Platt scaling: a two-parameter logistic map; stable on small calibration slices."""
    return Sigmoid()


class Isotonic:
    def __init__(self) -> None:
        self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, scores: np.ndarray, y: np.ndarray) -> Isotonic:
        _check(scores, y)
        self.model.fit(np.asarray(scores, dtype=float), y)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(scores, dtype=float))


@CALIBRATION.register("isotonic")
def isotonic(params: NoParams) -> Isotonic:
    """Monotone step function; flexible, needs more calibration rows than sigmoid."""
    return Isotonic()
