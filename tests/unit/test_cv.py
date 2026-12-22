import pytest

from tabkit.core.registry import CV
from tabkit.split import LeakageError, check_temporal_order


def test_rolling_origin_moves_the_test_window_forward(toy, schema):
    folds = CV.create({"impl": "rolling_origin", "folds": 3, "test": 0.15}).folds(toy, schema)
    assert len(folds) == 3
    for fold in folds:
        check_temporal_order(fold, "timestamp")
        assert abs(len(fold.test) / len(toy) - 0.15) < 0.02
    starts = [f.test.timestamp.min() for f in folds]
    assert starts == sorted(starts)
    assert folds[0].test.timestamp.max() < folds[1].test.timestamp.min()
    assert len(folds[0].train) < len(folds[2].train)


def test_rolling_origin_rejects_a_fold_without_both_classes(schema):
    import pandas as pd

    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=100, freq="h"),
            "is_fraud": [0, 1] * 30 + [0] * 40,
        }
    )
    with pytest.raises(ValueError, match="fold 1/3 test slice has a single class"):
        CV.create({"impl": "rolling_origin", "folds": 3, "test": 0.1}).folds(frame, schema)


def test_rolling_origin_needs_room_for_training():
    with pytest.raises(ValueError, match="10%"):
        CV.create({"impl": "rolling_origin", "folds": 5, "test": 0.2})


def test_group_kfold_never_shares_an_entity_between_slices(toy, schema):
    no_time = schema.model_copy(update={"time": None})
    folds = CV.create({"impl": "group_kfold", "folds": 4}).folds(toy, no_time)
    assert len(folds) == 4
    tested = set()
    for fold in folds:
        train, cal, test = (set(p.card_id) for p in (fold.train, fold.calibration, fold.test))
        assert not (train & test) and not (cal & test) and not (train & cal)
        tested |= test
    assert tested == set(toy.card_id)


def test_stratified_kfold_repeats_with_new_shuffles(toy, schema):
    no_time = schema.model_copy(update={"time": None})
    folds = CV.create({"impl": "stratified_kfold", "folds": 3, "repeats": 2}).folds(toy, no_time)
    assert len(folds) == 6
    rate = toy.is_fraud.mean()
    for fold in folds:
        assert abs(fold.test.is_fraud.mean() - rate) < 0.005
        assert sum(fold.sizes().values()) == len(toy)
    assert set(folds[0].test.index) != set(folds[3].test.index)


def test_repeats_are_capped_at_three():
    with pytest.raises(ValueError):
        CV.create({"impl": "stratified_kfold", "repeats": 4})


@pytest.mark.parametrize("impl", ["group_kfold", "stratified_kfold"])
def test_shuffled_cv_is_refused_on_time_data(toy, schema, impl):
    with pytest.raises(LeakageError, match="rolling_origin"):
        CV.create({"impl": impl}).folds(toy, schema)


def test_shuffled_cv_with_opt_in_warns(toy, schema):
    with pytest.warns(UserWarning, match="inflates"):
        folds = CV.create({"impl": "stratified_kfold", "allow_leakage": True}).folds(toy, schema)
    assert folds[0].notes
