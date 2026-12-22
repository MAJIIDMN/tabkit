"""Metrics stage: named score metrics plus decision, capacity and calibration summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn import metrics as skm

from tabkit.core.registry import METRICS, NoParams

EPS = 1e-15


@METRICS.register("pr_auc")
def pr_auc(params: NoParams):
    """Average precision (area under the precision-recall curve); primary for rare positives."""
    return lambda y, p: float(skm.average_precision_score(y, p))


@METRICS.register("roc_auc")
def roc_auc(params: NoParams):
    """Area under the ROC curve; reads optimistic when positives are rare."""
    return lambda y, p: float(skm.roc_auc_score(y, p))


def _lower_is_better(fn):
    fn.lower_is_better = True
    return fn


def lower_is_better(impl: str) -> bool:
    """Whether a registered metric is an error (rank ascending) rather than a score."""
    return getattr(METRICS.create({"impl": impl}), "lower_is_better", False)


@METRICS.register("brier")
def brier(params: NoParams):
    """Mean squared error of the probabilities; lower is better."""
    return _lower_is_better(lambda y, p: float(skm.brier_score_loss(y, p)))


@METRICS.register("log_loss")
def log_loss(params: NoParams):
    """Cross-entropy of the probabilities; lower is better."""
    return _lower_is_better(
        lambda y, p: float(skm.log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]))
    )


class FprParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fpr: float = Field(0.01, gt=0, lt=1)


def recall_at_fpr_value(y: np.ndarray, p: np.ndarray, fpr: float) -> float:
    fprs, tprs, _ = skm.roc_curve(y, p)
    return float(tprs[fprs <= fpr].max())


@METRICS.register("recall_at_fpr", FprParams)
def recall_at_fpr(params: FprParams):
    """Highest recall reachable while the false-positive rate stays at or below `fpr`."""
    return lambda y, p: recall_at_fpr_value(y, p, params.fpr)


class BinParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bins: int = Field(10, ge=2)


@METRICS.register("ece", BinParams)
def ece(params: BinParams):
    """Expected calibration error over equal-width probability bins."""

    def compute(y, p):
        table = reliability_table(y, p, params.bins)
        return float(sum(r["n"] * abs(r["mean_pred"] - r["frac_pos"]) for r in table) / len(y))

    return _lower_is_better(compute)


def bootstrap_intervals(
    y: np.ndarray,
    values: np.ndarray,
    fns: dict,
    n: int,
    seed: int = 0,
    level: float = 0.95,
    both_classes: bool = True,
) -> dict[str, list[float]]:
    """Percentile interval of each fn(y, values) over `n` resamples of the rows with replacement.

    With `both_classes`, resamples holding a single class are skipped so rank metrics stay
    defined; turn it off for quantities defined on any sample, such as a total cost.
    """
    y, values = np.asarray(y), np.asarray(values)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {label: [] for label in fns}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if both_classes and len(np.unique(y[idx])) < 2:
            continue
        for label, fn in fns.items():
            draws[label].append(fn(y[idx], values[idx]))
    tail = (1 - level) / 2 * 100
    return {
        label: [float(np.percentile(d, tail)), float(np.percentile(d, 100 - tail))]
        for label, d in draws.items()
        if d
    }


def metric_label(impl: str, params: dict) -> str:
    """`recall_at_fpr` + {fpr: 0.01} -> `recall_at_fpr@0.01`; no params -> the bare name."""
    return f"{impl}@{','.join(str(v) for v in params.values())}" if params else impl


def decision_summary(y: np.ndarray, flags: np.ndarray, costs) -> dict[str, float]:
    """Confusion counts, precision, recall and total cost for a set of boolean flags."""
    y, flags = np.asarray(y).astype(bool), np.asarray(flags).astype(bool)
    tp, fp = int((flags & y).sum()), int((flags & ~y).sum())
    fn, tn = int((~flags & y).sum()), int((~flags & ~y).sum())
    total = tp * costs.tp + fp * costs.fp + fn * costs.fn + tn * costs.tn
    return {
        "flagged": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "total_cost": float(total),
    }


def rank_within_period(scores: np.ndarray, times: pd.Series, period: str) -> np.ndarray:
    """1 for the highest score of each period, 2 for the next, ...; ties broken by row order."""
    frame = pd.DataFrame({"s": np.asarray(scores), "t": times.to_numpy()})
    grouped = frame.groupby(pd.Grouper(key="t", freq=period))["s"]
    return grouped.rank(ascending=False, method="first").to_numpy()


def precision_at_n(
    y: np.ndarray, scores: np.ndarray, times: pd.Series, n: int, period: str
) -> dict[str, float]:
    """Review the top `n` scores in each period: mean precision and share of positives caught."""
    frame = pd.DataFrame({"y": np.asarray(y), "t": times.to_numpy()})
    top = frame[rank_within_period(scores, times, period) <= n]
    per_period = top.groupby(pd.Grouper(key="t", freq=period))["y"].mean().dropna()
    return {
        "n": n,
        "period": period,
        "periods": int(len(per_period)),
        "precision_at_n": float(per_period.mean()) if len(per_period) else 0.0,
        "recall_at_n": float(top["y"].sum() / frame["y"].sum()) if frame["y"].sum() else 0.0,
    }


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Mean predicted probability vs observed positive rate per equal-width bin (empty bins dropped)."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            rows.append(
                {
                    "lo": float(edges[b]),
                    "hi": float(edges[b + 1]),
                    "n": int(mask.sum()),
                    "mean_pred": float(p[mask].mean()),
                    "frac_pos": float(y[mask].mean()),
                }
            )
    return rows


def per_period_pr_auc(
    y: np.ndarray, scores: np.ndarray, times: pd.Series, period: str
) -> list[dict[str, object]]:
    """PR-AUC per calendar period, to show whether quality drifts over time."""
    frame = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(scores), "t": times.to_numpy()})
    offset = pd.tseries.frequencies.to_offset(period)
    sub_daily = isinstance(offset, pd.offsets.Tick) and offset.nanos < pd.Timedelta(days=1).value
    rows = []
    for start, part in frame.groupby(pd.Grouper(key="t", freq=period)):
        if part.empty:
            continue
        positives = int(part["y"].sum())
        value = (
            float(skm.average_precision_score(part["y"], part["s"]))
            if 0 < positives < len(part)
            else None
        )
        rows.append(
            {
                "period": str(start) if sub_daily else str(start.date()),
                "rows": len(part),
                "positives": positives,
                "pr_auc": value,
            }
        )
    return rows
