"""Threshold stage: turn scores into actions. Rules are fit on the calibration slice."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from tabkit.config import Capacity, CostMatrix
from tabkit.core.registry import THRESHOLDS, NoParams


def min_cost_threshold(scores: np.ndarray, y: np.ndarray, costs: CostMatrix) -> float:
    """Threshold t (flag when score >= t) with the lowest total cost; ties go to the higher t."""
    scores, y = np.asarray(scores, dtype=float), np.asarray(y).astype(bool)
    order = np.argsort(-scores, kind="stable")
    s, ys = scores[order], y[order]
    tp = np.concatenate([[0], np.cumsum(ys)])
    fp = np.concatenate([[0], np.cumsum(~ys)])
    fn, tn = ys.sum() - tp, (~ys).sum() - fp
    cost = tp * costs.tp + fp * costs.fp + fn * costs.fn + tn * costs.tn
    # Flagging the first k rows is only expressible when score k-1 differs from score k.
    valid = np.ones(len(cost), dtype=bool)
    valid[1:-1] = s[:-1] != s[1:]
    k = int(np.flatnonzero(valid)[np.argmin(cost[valid])])
    return float(np.nextafter(1.0, 2.0)) if k == 0 else float(s[k - 1])


class CostRule:
    def __init__(self, costs: CostMatrix):
        self.costs = costs
        self.threshold = 0.5

    def fit(self, scores: np.ndarray, y: np.ndarray, frame: pd.DataFrame) -> CostRule:
        if len(scores) == 0:
            raise ValueError("the cost threshold needs a non-empty calibration slice")
        self.threshold = min_cost_threshold(scores, y, self.costs)
        return self

    def decide(self, scores: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(scores) >= self.threshold

    def describe(self) -> str:
        c = self.costs
        return f"cost-minimising threshold {self.threshold:.4f} (fn={c.fn:g}, fp={c.fp:g}, tp={c.tp:g})"


@THRESHOLDS.register("cost")
def cost(params: NoParams, costs: CostMatrix, **_) -> CostRule:
    """Threshold that minimises total cost from evaluation.costs on the calibration slice."""
    return CostRule(costs)


class CapacityParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int | None = Field(None, ge=1, description="Default: evaluation.capacity.n.")
    period: str | None = Field(None, description="Default: evaluation.capacity.period.")


class CapacityRule:
    def __init__(self, n: int, period: str, time: str | None):
        if not time:
            raise ValueError("the capacity rule needs schema.time to group rows by period")
        self.n, self.period, self.time = n, period, time

    def fit(self, scores: np.ndarray, y: np.ndarray, frame: pd.DataFrame) -> CapacityRule:
        return self

    def decide(self, scores: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
        ranked = pd.DataFrame({"s": np.asarray(scores), "t": frame[self.time].to_numpy()})
        rank = ranked.groupby(pd.Grouper(key="t", freq=self.period))["s"].rank(
            ascending=False, method="first"
        )
        return (rank <= self.n).to_numpy()

    def describe(self) -> str:
        return f"top {self.n} scores per {self.period}"


@THRESHOLDS.register("capacity", CapacityParams)
def capacity(
    params: CapacityParams, capacity: Capacity, time: str | None = None, **_
) -> CapacityRule:
    """Flag the N highest scores per period, matching a review team's fixed capacity."""
    return CapacityRule(params.n or capacity.n, params.period or capacity.period, time)


class FixedParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    threshold: float = Field(0.5, ge=0, le=1)


class FixedRule:
    def __init__(self, threshold: float):
        self.threshold = threshold

    def fit(self, scores: np.ndarray, y: np.ndarray, frame: pd.DataFrame) -> FixedRule:
        return self

    def decide(self, scores: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(scores) >= self.threshold

    def describe(self) -> str:
        return f"fixed threshold {self.threshold:g}"


@THRESHOLDS.register("fixed", FixedParams)
def fixed(params: FixedParams, **_) -> FixedRule:
    """Flag scores at or above a set threshold (0.5 by default)."""
    return FixedRule(params.threshold)
