import pandas as pd
import pytest

from tabkit.core.registry import DATASETS
from tabkit.core.schema import DataSchema
from tabkit.data.synthetic import make_transactions
from tabkit.data.validate import SchemaError, validate

SCHEMA = DataSchema(
    target="is_fraud",
    time="timestamp",
    entity="card_id",
    id="transaction_id",
    numeric=["amount"],
    categorical=["merchant_category", "channel"],
)


def test_generator_is_seeded_imbalanced_and_time_sorted():
    a = make_transactions(n_rows=3000, seed=1)
    b = make_transactions(n_rows=3000, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 3000
    assert a["is_fraud"].sum() == 45
    assert a["timestamp"].is_monotonic_increasing
    assert a["transaction_id"].is_unique
    assert not make_transactions(n_rows=3000, seed=2).equals(a)


def test_fraud_differs_from_legit_but_overlaps():
    df = make_transactions(n_rows=8000, seed=0)
    fraud, legit = df[df.is_fraud == 1], df[df.is_fraud == 0]
    assert fraud["amount"].median() > legit["amount"].median()
    assert (legit["amount"] > fraud["amount"].median()).any()
    assert (fraud["channel"] == "online").mean() > (legit["channel"] == "online").mean()


def test_validate_coerces_types():
    raw = make_transactions(n_rows=500, seed=0)
    raw["timestamp"] = raw["timestamp"].astype(str)
    out = validate(raw, SCHEMA)
    assert pd.api.types.is_datetime64_any_dtype(out["timestamp"])
    assert out["amount"].dtype == float


def test_validate_reports_every_problem():
    raw = make_transactions(n_rows=500, seed=0)
    raw["timestamp"] = raw["timestamp"].astype(str)
    raw.loc[0, "timestamp"] = "not a date"
    raw["amount"] = raw["amount"].astype(object)
    raw.loc[1, "amount"] = "abc"
    with pytest.raises(SchemaError, match="unparseable") as err:
        validate(raw, SCHEMA)
    assert "non-numeric" in str(err.value)


def test_validate_rejects_missing_columns_and_bad_target():
    raw = make_transactions(n_rows=500, seed=0)
    with pytest.raises(SchemaError, match="missing columns"):
        validate(raw.drop(columns="channel"), SCHEMA)
    raw["is_fraud"] = 2
    with pytest.raises(SchemaError, match="binary"):
        validate(raw, SCHEMA)
    raw["is_fraud"] = 0
    with pytest.raises(SchemaError, match="single class"):
        validate(raw, SCHEMA)


def test_csv_dataset_round_trip(tmp_path):
    path = tmp_path / "t.csv"
    make_transactions(n_rows=400, seed=0).to_csv(path, index=False)
    frame = DATASETS.create({"impl": "csv", "path": str(path)}).load()
    assert len(frame) == 400
    with pytest.raises(FileNotFoundError, match="make data"):
        DATASETS.create({"impl": "csv", "path": str(tmp_path / "nope.csv")}).load()


def test_synthetic_dataset_stage():
    frame = DATASETS.create({"impl": "synthetic", "n_rows": 300, "seed": 3}).load()
    assert len(frame) == 300


def test_validate_converts_aware_times_to_naive_utc():
    raw = make_transactions(n_rows=300, seed=0)
    raw["timestamp"] = raw["timestamp"].dt.tz_localize("Asia/Jakarta")
    out = validate(raw, SCHEMA)
    assert out["timestamp"].dt.tz is None
    assert out["timestamp"].iloc[0] == raw["timestamp"].iloc[0].tz_convert(None)


def test_validate_resets_a_duplicated_index():
    raw = make_transactions(n_rows=300, seed=0)
    raw.index = [0] * len(raw)
    assert validate(raw, SCHEMA).index.is_unique


@pytest.mark.parametrize("bad", [0.7, "yes"])
def test_validate_rejects_non_binary_values(bad):
    raw = make_transactions(n_rows=300, seed=0)
    raw["is_fraud"] = raw["is_fraud"].astype(object)
    raw.loc[0, "is_fraud"] = bad
    with pytest.raises(SchemaError, match="binary"):
        validate(raw, SCHEMA)


def test_validate_accepts_bool_and_float_targets():
    raw = make_transactions(n_rows=300, seed=0)
    for kind in [bool, float]:
        out = validate(raw.assign(is_fraud=raw["is_fraud"].astype(kind)), SCHEMA)
        assert out["is_fraud"].tolist() == raw["is_fraud"].tolist()


def fake_openml(**kwargs):
    from sklearn.utils import Bunch

    frame = pd.DataFrame(
        {
            "duration": [6, 48, 12, 24],
            "purpose": pd.Categorical(["radio/tv", "education", "radio/tv", "car"]),
            "class": pd.Categorical(["good", "bad", "good", "bad"]),
        }
    )
    fake_openml.calls.append(kwargs)
    return Bunch(frame=frame, target_names=["class"])


def test_openml_dataset_maps_the_positive_label(monkeypatch, tmp_path):
    from sklearn import datasets

    fake_openml.calls = []
    monkeypatch.setattr(datasets, "fetch_openml", fake_openml)
    stage = DATASETS.create(
        {"impl": "openml", "data_id": 31, "positive": "bad", "cache": str(tmp_path)}
    )
    frame = stage.load()
    assert frame["class"].tolist() == [0, 1, 0, 1]
    assert frame["purpose"].dtype == object
    assert fake_openml.calls[0]["data_id"] == 31


def test_openml_dataset_rejects_an_unknown_positive_label(monkeypatch):
    from sklearn import datasets

    fake_openml.calls = []
    monkeypatch.setattr(datasets, "fetch_openml", fake_openml)
    with pytest.raises(ValueError, match="'fraud'"):
        DATASETS.create({"impl": "openml", "name": "credit-g", "positive": "fraud"}).load()


def test_openml_dataset_needs_a_name_or_id():
    with pytest.raises(ValueError, match="name or data_id"):
        DATASETS.create({"impl": "openml", "positive": "bad"})


def test_committed_openml_config_validates_without_network():
    from tabkit.config import load_config

    config = load_config("configs/openml-credit-g.yaml")
    assert config.dataset.impl == "openml" and config.data_schema.time is None


def test_validate_keeps_float32_columns_and_upcasts_the_rest():
    frame = make_transactions(n_rows=300, seed=0)
    frame["amount"] = frame["amount"].astype("float32")
    frame["small"] = pd.Series(range(300), dtype="int16")
    schema = SCHEMA.model_copy(update={"numeric": ["amount", "small"]})

    out = validate(frame, schema)

    assert out["amount"].dtype == "float32"
    assert out["small"].dtype == "float64"
