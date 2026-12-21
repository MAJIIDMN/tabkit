import numpy as np
import pandas as pd
import pytest

from tabkit.config import Capacity, CostMatrix
from tabkit.core.registry import THRESHOLDS
from tabkit.metrics import decision_summary
from tabkit.threshold import min_cost_threshold

DEPS = {"costs": CostMatrix(fn=100, fp=5), "capacity": Capacity(n=2, period="1D"), "time": "t"}


def make(impl, **params):
    return THRESHOLDS.create({"impl": impl, **params}, **DEPS)


def brute_force(scores, y, costs):
    candidates = np.append(np.unique(scores), np.inf)
    totals = [decision_summary(y, scores >= t, costs)["total_cost"] for t in candidates]
    return min(totals)


@pytest.mark.parametrize("seed", range(5))
def test_min_cost_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(300) < 0.05).astype(int)
    scores = np.round(np.clip(0.3 * y + rng.random(300) * 0.7, 0, 1), 2)  # rounding forces ties
    costs = CostMatrix(fn=100, fp=5, tp=1)
    t = min_cost_threshold(scores, y, costs)
    assert decision_summary(y, scores >= t, costs)["total_cost"] == brute_force(scores, y, costs)


def test_cost_rule_flags_nothing_when_misses_are_cheap():
    y, s = np.array([0, 0, 1]), np.array([0.6, 0.5, 0.2])
    rule = THRESHOLDS.create({"impl": "cost"}, costs=CostMatrix(fn=1, fp=50)).fit(s, y, None)
    assert not rule.decide(s, None).any()


def test_cost_rule_picks_threshold_on_fit_data():
    y, s = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    rule = make("cost").fit(s, y, None)
    assert rule.threshold == 0.6
    assert rule.decide(np.array([0.59, 0.6]), None).tolist() == [False, True]
    assert "0.6000" in rule.describe()


def test_capacity_rule_top_n_per_period():
    frame = pd.DataFrame({"t": pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"] * 3)})
    s = np.array([0.9, 0.1, 0.5, 0.2, 0.3, 0.4])
    flags = make("capacity").fit(s, None, frame).decide(s, frame)
    assert flags.tolist() == [True, False, True, False, True, True]
    assert make("capacity", n=1).describe() == "top 1 scores per 1D"
    with pytest.raises(ValueError, match="schema.time"):
        THRESHOLDS.create({"impl": "capacity"}, capacity=Capacity(), time=None)


def test_fixed_rule():
    rule = make("fixed", threshold=0.3)
    assert rule.decide(np.array([0.29, 0.3]), None).tolist() == [False, True]
