import numpy as np
import pandas as pd
import pytest

from tabkit.core.registry import EXPLAIN, MODELS


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 3000
    frame = pd.DataFrame(
        {
            "signal": rng.normal(size=n),
            "noise": rng.normal(size=n),
            "shade": rng.choice(["red", "blue"], size=n),
        }
    )
    logit = -3 + 2.5 * frame.signal + 0.8 * (frame.shade == "red")
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return frame, y


COLUMNS = ["shade", "signal", "noise"]


def fit(impl, frame, y):
    model = MODELS.create({"impl": impl}, numeric=["signal", "noise"], categorical=["shade"])
    return model.fit(frame, y)


def test_permutation_ranks_the_informative_column_first(data):
    frame, y = data
    model = fit("hgb", frame.iloc[:2000], y[:2000])
    explainer = EXPLAIN.create({"impl": "permutation", "n_repeats": 3})
    out = explainer.explain(model, frame.iloc[2000:], y[2000:], COLUMNS)
    ranked = [r["feature"] for r in out["importance"]]
    assert ranked[0] == "signal"
    noise = next(r for r in out["importance"] if r["feature"] == "noise")
    assert abs(noise["mean"]) < 0.05


def test_linear_contributions_add_up_to_the_log_odds(data):
    frame, y = data
    model = fit("logreg", frame, y)
    explainer = EXPLAIN.create({"impl": "linear", "top_rows": 4})
    contrib = explainer.contributions(model, frame)
    assert list(contrib.columns) == ["shade", "signal", "noise"]
    p = model.predict_proba(frame)
    intercept = model.pipeline.named_steps["model"].intercept_[0]
    np.testing.assert_allclose(contrib.sum(axis=1) + intercept, np.log(p / (1 - p)), atol=1e-6)

    out = explainer.explain(model, frame, y, COLUMNS)
    assert out["importance"][0]["feature"] == "signal"
    assert len(out["rows"]) == 4
    assert out["rows"][0]["score"] == pytest.approx(p.max())


def test_linear_explainer_refuses_tree_models(data):
    frame, y = data
    with pytest.raises(ValueError, match="logreg"):
        EXPLAIN.create({"impl": "linear"}).explain(fit("hgb", frame, y), frame, y, COLUMNS)
