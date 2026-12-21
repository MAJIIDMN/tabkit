import pandas as pd
import pytest

from tabkit.core.registry import SPLITS
from tabkit.core.schema import Split
from tabkit.split import LeakageError, check_temporal_order


def test_temporal_holdout_orders_slices_in_time(toy, schema):
    split = SPLITS.create({"impl": "temporal_holdout", "calibration": 0.2, "test": 0.3}).split(
        toy, schema
    )
    assert sum(split.sizes().values()) == len(toy)
    assert split.train.timestamp.max() < split.calibration.timestamp.min()
    assert split.calibration.timestamp.max() < split.test.timestamp.min()
    assert abs(len(split.test) / len(toy) - 0.3) < 0.02


def test_temporal_holdout_keeps_equal_timestamps_together(schema):
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01"] * 6 + ["2024-01-02"] * 4),
            "is_fraud": [0, 1] * 5,
        }
    )
    split = SPLITS.create({"impl": "temporal_holdout", "calibration": 0.0, "test": 0.3}).split(
        frame, schema
    )
    assert split.sizes() == {"train": 6, "calibration": 0, "test": 4}


def test_random_split_is_refused_on_time_data(toy, schema):
    with pytest.raises(LeakageError, match="temporal_holdout"):
        SPLITS.create({"impl": "random"}).split(toy, schema)


def test_random_split_with_explicit_opt_in_warns(toy, schema):
    with pytest.warns(UserWarning, match="inflates"):
        split = SPLITS.create({"impl": "random", "allow_leakage": True}).split(toy, schema)
    assert sum(split.sizes().values()) == len(toy)
    assert split.notes


def test_random_split_without_time_column(toy, schema):
    no_time = schema.model_copy(update={"time": None})
    split = SPLITS.create({"impl": "random", "test": 0.25}).split(toy, no_time)
    rate = toy.is_fraud.mean()
    assert abs(split.test.is_fraud.mean() - rate) < 0.005


def test_guard_rejects_overlap(toy):
    shuffled = toy.sample(frac=1.0, random_state=0)
    half = len(shuffled) // 2
    bad = Split(
        train=shuffled.iloc[:half], calibration=shuffled.iloc[:0], test=shuffled.iloc[half:]
    )
    with pytest.raises(LeakageError, match="leak"):
        check_temporal_order(bad, "timestamp")


def test_fractions_leave_room_for_training():
    with pytest.raises(ValueError, match="10%"):
        SPLITS.create({"impl": "temporal_holdout", "calibration": 0.5, "test": 0.45})
