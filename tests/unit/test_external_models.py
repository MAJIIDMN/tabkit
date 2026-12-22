"""Adapters for optional libraries. CI does not install them: a stand-in module checks the wiring,
and the tests against the real library skip when it is missing."""

import sys
import types

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from tabkit.core.registry import MODELS
from tabkit.external_models import LIBRARIES

CASES = [
    ("lightgbm", "lightgbm", "LGBMClassifier"),
    ("xgboost", "xgboost", "XGBClassifier"),
    ("catboost", "catboost", "CatBoostClassifier"),
    ("tabpfn", "tabpfn", "TabPFNClassifier"),
]


class StandIn(HistGradientBoostingClassifier):
    """Accepts any constructor keywords, like the real libraries, and records them."""

    received: dict = {}

    def __init__(self, **kwargs):
        StandIn.received = kwargs
        super().__init__(max_iter=20)


def fit(impl, prepared, weights=False, **params):
    feats, split = prepared
    y = split.train.is_fraud.to_numpy()
    model = MODELS.create(
        {"impl": impl, **params}, numeric=feats.numeric, categorical=feats.categorical, seed=3
    )
    w = np.where(y == 1, 10.0, 1.0) if weights else None
    return model.fit(split.train, y, w).predict_proba(split.test)


@pytest.fixture(scope="module")
def prepared(toy, schema):
    from tabkit.core.registry import FEATURES, SPLITS

    feats = FEATURES.create({"impl": "window", "value": "amount"}).transform(toy, schema)
    return feats, SPLITS.create({"impl": "temporal_holdout"}).split(feats.frame, schema)


@pytest.mark.parametrize(("impl", "module", "cls"), CASES)
def test_adapter_wiring_with_a_stand_in(monkeypatch, prepared, impl, module, cls):
    monkeypatch.setitem(sys.modules, module, types.SimpleNamespace(**{cls: StandIn}))
    scores = fit(impl, prepared, options={"extra_flag": 1})
    assert ((scores >= 0) & (scores <= 1)).all()
    assert StandIn.received["extra_flag"] == 1


@pytest.mark.parametrize(("impl", "module", "cls"), CASES)
def test_missing_library_names_the_extra(monkeypatch, prepared, impl, module, cls):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match=f"--extra {impl}"):
        fit(impl, prepared)


def test_tabpfn_refuses_sample_weights(monkeypatch, prepared):
    monkeypatch.setitem(sys.modules, "tabpfn", types.SimpleNamespace(TabPFNClassifier=StandIn))
    with pytest.raises(ValueError, match="imbalance: none"):
        fit("tabpfn", prepared, weights=True)


@pytest.mark.parametrize("impl", ["lightgbm", "xgboost", "catboost"])
def test_real_library_beats_the_prior(prepared, impl):
    pytest.importorskip(LIBRARIES[impl].module)
    feats, split = prepared
    y_test = split.test.is_fraud.to_numpy()
    from sklearn.metrics import average_precision_score

    assert average_precision_score(y_test, fit(impl, prepared, weights=True)) > 3 * y_test.mean()
