import numpy as np
import pandas as pd
import pytest

from tabkit.core.registry import FEATURES

SPEC = {"impl": "window", "value": "amount", "windows": ["1h", "24h"]}


def build(frame, schema, spec=SPEC):
    return FEATURES.create(spec).transform(frame, schema)


def test_hand_computed_example(schema):
    frame = pd.DataFrame(
        {
            "card_id": ["a", "a", "a", "a", "b"],
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 10:00",
                    "2024-01-01 10:00",
                    "2024-01-01 10:30",
                    "2024-01-01 12:00",
                    "2024-01-01 10:15",
                ]
            ),
            "amount": [10.0, 20.0, 30.0, 60.0, 5.0],
            "merchant_category": "x",
            "channel": "pos",
            "is_fraud": 0,
        }
    )
    out = build(frame, schema).frame
    # Rows 0 and 1 share a timestamp, so neither sees the other.
    assert out["amount_count_1h"].tolist() == [0, 0, 2, 0, 0]
    assert out["amount_sum_24h"].tolist() == [0, 0, 30, 60, 0]
    assert out["past_count"].tolist() == [0, 0, 2, 3, 0]
    assert out.loc[3, "amount_past_mean"] == 20.0
    assert out.loc[3, "amount_vs_past_mean"] == 3.0
    assert np.isnan(out.loc[0, "amount_past_mean"])
    assert out["secs_since_last"].tolist()[2:4] == [1800, 5400]
    assert np.isnan(out.loc[1, "secs_since_last"])


def test_shuffled_input_gives_identical_features(toy, schema):
    a = build(toy, schema).frame
    b = build(toy.sample(frac=1.0, random_state=7), schema).frame.loc[a.index]
    pd.testing.assert_frame_equal(a, b)


def test_future_rows_do_not_change_past_features(toy, schema):
    cut = toy.timestamp.quantile(0.6)
    full = build(toy, schema).frame
    future = toy.timestamp >= cut
    changed = toy.copy()
    changed.loc[future, "amount"] = changed.loc[future, "amount"] * 50
    redone = build(changed, schema).frame
    feats = [c for c in full.columns if c not in toy.columns]
    pd.testing.assert_frame_equal(full.loc[~future, feats], redone.loc[~future, feats])


def test_feature_lists_and_none_stage(toy, schema):
    feats = build(toy, schema)
    assert "amount" in feats.numeric and "amount_count_1h" in feats.numeric
    assert "hour" in feats.numeric
    assert feats.categorical == ["merchant_category", "channel"]
    plain = FEATURES.create({"impl": "none"}).transform(toy, schema)
    assert plain.numeric == ["amount"]


def test_window_needs_time_entity_and_value(toy, schema):
    with pytest.raises(ValueError, match="schema.time and schema.entity"):
        build(toy, schema.model_copy(update={"entity": None}))
    with pytest.raises(ValueError, match="not in the data"):
        build(toy, schema, {"impl": "window", "value": "nope"})
