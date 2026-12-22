import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from tabkit.core.registry import FEATURES, IMBALANCE, MODELS, SPLITS


@pytest.fixture(scope="module")
def prepared(toy, schema):
    feats = FEATURES.create({"impl": "window", "value": "amount"}).transform(toy, schema)
    split = SPLITS.create({"impl": "temporal_holdout"}).split(feats.frame, schema)
    return feats, split


@pytest.mark.parametrize("impl", ["logreg", "hgb", "dummy", "isolation_forest"])
def test_models_fit_and_score(prepared, impl):
    feats, split = prepared
    model = MODELS.create(
        {"impl": impl}, numeric=feats.numeric, categorical=feats.categorical, seed=0
    )
    model.fit(split.train, split.train.is_fraud.to_numpy())
    scores = model.predict_proba(split.test)
    assert scores.shape == (len(split.test),)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_hgb_beats_the_prior_on_toy_data(prepared):
    feats, split = prepared
    y_test = split.test.is_fraud.to_numpy()
    model = MODELS.create(
        {"impl": "hgb", "max_iter": 100}, numeric=feats.numeric, categorical=feats.categorical
    ).fit(split.train, split.train.is_fraud.to_numpy())
    assert average_precision_score(y_test, model.predict_proba(split.test)) > 3 * y_test.mean()


def test_isolation_forest_ranks_without_labels(prepared):
    feats, split = prepared
    y_train, y_test = split.train.is_fraud.to_numpy(), split.test.is_fraud.to_numpy()

    def scores(labels):
        model = MODELS.create(
            {"impl": "isolation_forest"}, numeric=feats.numeric, categorical=feats.categorical
        )
        return model.fit(split.train, labels).predict_proba(split.test)

    unsupervised = scores(y_train)
    assert np.array_equal(unsupervised, scores(np.zeros_like(y_train)))
    assert average_precision_score(y_test, unsupervised) > y_test.mean()


def test_unseen_category_does_not_crash(prepared):
    feats, split = prepared
    test = split.test.copy()
    test["merchant_category"] = "never-seen"
    for impl in ["logreg", "hgb", "isolation_forest"]:
        model = MODELS.create(
            {"impl": impl}, numeric=feats.numeric, categorical=feats.categorical
        ).fit(split.train, split.train.is_fraud.to_numpy())
        assert np.isfinite(model.predict_proba(test)).all()


def test_balanced_class_weights():
    y = np.array([0] * 98 + [1] * 2)
    w = IMBALANCE.create({"impl": "class_weight"}).weights(y)
    assert w[y == 1].sum() == pytest.approx(w[y == 0].sum())
    fixed = IMBALANCE.create({"impl": "class_weight", "positive_weight": 10}).weights(y)
    assert set(fixed) == {1.0, 10.0}
    assert IMBALANCE.create({"impl": "none"}).weights(y) is None
    with pytest.raises(ValueError, match="both classes"):
        IMBALANCE.create({"impl": "class_weight"}).weights(np.zeros(5))


def test_undersampling_keeps_every_positive_and_ratio_negatives():
    y = np.array([0] * 900 + [1] * 30)
    w = IMBALANCE.create({"impl": "undersample", "ratio": 5, "seed": 1}).weights(y)
    assert set(w) == {0.0, 1.0}
    assert w[y == 1].sum() == 30 and w[y == 0].sum() == 150
    again = IMBALANCE.create({"impl": "undersample", "ratio": 5, "seed": 1}).weights(y)
    assert np.array_equal(w, again)
    everything = IMBALANCE.create({"impl": "undersample", "ratio": 100}).weights(y)
    assert everything.sum() == len(y)
    with pytest.raises(ValueError, match="no positives"):
        IMBALANCE.create({"impl": "undersample"}).weights(np.zeros(50))


def test_weights_change_the_fit(prepared):
    feats, split = prepared
    y = split.train.is_fraud.to_numpy()
    w = IMBALANCE.create({"impl": "class_weight"}).weights(y)

    def mean_score(weights):
        model = MODELS.create(
            {"impl": "logreg"}, numeric=feats.numeric, categorical=feats.categorical
        )
        return model.fit(split.train, y, weights).predict_proba(split.test).mean()

    assert mean_score(w) > 5 * mean_score(None)


def test_hgb_handles_high_cardinality_categories(prepared):
    feats, split = prepared
    train = split.train.copy()
    train["merchant_category"] = [f"m{i}" for i in range(len(train))]
    model = MODELS.create(
        {"impl": "hgb", "max_iter": 5}, numeric=feats.numeric, categorical=feats.categorical
    ).fit(train, train.is_fraud.to_numpy())
    assert np.isfinite(model.predict_proba(split.test)).all()
