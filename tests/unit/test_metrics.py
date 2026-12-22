import numpy as np
import pandas as pd
import pytest

from tabkit.config import CostMatrix
from tabkit.core.registry import METRICS
from tabkit.metrics import (
    decision_summary,
    per_period_pr_auc,
    precision_at_n,
    reliability_table,
)

Y = np.array([0, 0, 0, 0, 1, 0, 1, 1])
P = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.6, 0.8, 0.9])


def metric(impl, **params):
    return METRICS.create({"impl": impl, **params})


def test_perfect_ranking_scores():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
    assert metric("pr_auc")(y, p) == 1.0
    assert metric("roc_auc")(y, p) == 1.0
    assert metric("recall_at_fpr", fpr=0.01)(y, p) == 1.0


def test_recall_at_fpr_by_hand():
    # Thresholds above 0.6 flag 0.8 and 0.9: recall 2/3 with no false positive.
    assert metric("recall_at_fpr", fpr=0.01)(Y, P) == pytest.approx(2 / 3)
    # One false positive out of five negatives is FPR 0.2, which allows every positive.
    assert metric("recall_at_fpr", fpr=0.2)(Y, P) == 1.0


def test_probability_metrics():
    assert metric("brier")(Y, P) == pytest.approx(np.mean((P - Y) ** 2))
    assert metric("log_loss")(np.array([0, 1]), np.array([0.0, 1.0])) < 1e-10
    assert metric("ece", bins=2)(np.array([0, 1]), np.array([0.25, 0.75])) == pytest.approx(0.25)


def test_decision_summary_and_cost():
    costs = CostMatrix(fn=100, fp=5, tp=1, tn=0)
    flags = P >= 0.5
    s = decision_summary(Y, flags, costs)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (2, 1, 1, 4)
    assert s["total_cost"] == 2 * 1 + 1 * 5 + 1 * 100
    assert s["precision"] == pytest.approx(2 / 3)


def test_precision_at_n_per_day():
    times = pd.Series(pd.to_datetime(["2024-01-01"] * 4 + ["2024-01-02"] * 4))
    out = precision_at_n(Y, P, times, n=1, period="1D")
    # Day 1 top score 0.35 is a negative; day 2 top score 0.9 is a positive.
    assert out["precision_at_n"] == 0.5
    assert out["recall_at_n"] == pytest.approx(1 / 3)


def test_reliability_table_and_per_period():
    table = reliability_table(Y, P, bins=2)
    assert [r["n"] for r in table] == [5, 3]
    assert table[1]["frac_pos"] == pytest.approx(2 / 3)
    times = pd.Series(pd.to_datetime(["2024-01-05"] * 4 + ["2024-02-05"] * 4))
    rows = per_period_pr_auc(Y, P, times, "MS")
    assert [r["period"] for r in rows] == ["2024-01-01", "2024-02-01"]
    assert rows[0]["pr_auc"] is None and rows[1]["pr_auc"] is not None


def test_bootstrap_interval_brackets_the_point_estimate():
    from tabkit.metrics import bootstrap_intervals

    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    p = np.clip(0.05 + 0.4 * y + rng.normal(0, 0.1, 2000), 0, 1)
    fns = {"pr_auc": METRICS.create({"impl": "pr_auc"}), "brier": METRICS.create({"impl": "brier"})}
    out = bootstrap_intervals(y, p, fns, n=100, seed=1)
    for label, fn in fns.items():
        lo, hi = out[label]
        assert lo < fn(y, p) < hi
    assert out == bootstrap_intervals(y, p, fns, n=100, seed=1)


def test_error_metrics_declare_that_lower_is_better():
    from tabkit.metrics import lower_is_better

    assert [lower_is_better(m) for m in ["brier", "log_loss", "ece"]] == [True] * 3
    assert [lower_is_better(m) for m in ["pr_auc", "roc_auc", "recall_at_fpr"]] == [False] * 3


def test_cost_interval_keeps_resamples_without_positives():
    from tabkit.metrics import bootstrap_intervals

    y, flags = np.r_[1, np.zeros(39)], np.zeros(40, dtype=bool)
    costs = CostMatrix(fn=100, fp=5)

    def cost(yy, ff):
        return decision_summary(yy, ff, costs)["total_cost"]

    lo, _ = bootstrap_intervals(y, flags, {"cost": cost}, n=200, both_classes=False)["cost"]
    assert lo == 0.0


def test_per_period_labels_keep_the_time_for_sub_daily_periods():
    times = pd.Series(pd.date_range("2024-01-01", periods=8, freq="3h"))
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    scores = np.linspace(0, 1, 8)

    six_hourly = [r["period"] for r in per_period_pr_auc(y, scores, times, "6h")]
    daily = [r["period"] for r in per_period_pr_auc(y, scores, times, "1D")]

    assert six_hourly == [
        "2024-01-01 00:00:00",
        "2024-01-01 06:00:00",
        "2024-01-01 12:00:00",
        "2024-01-01 18:00:00",
    ]
    assert daily == ["2024-01-01"]
