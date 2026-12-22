import json

import joblib
import pytest
import yaml

from tabkit.config import load_config
from tabkit.pipeline import run
from tabkit.report import render_comparison, write_run
from tabkit.split import LeakageError

SMALL = {
    "dataset": {"impl": "synthetic", "n_rows": 4000, "n_entities": 200, "seed": 0},
    "evaluation": {"bootstrap": 0},
}


def small_config(name="toy.yaml", **extra):
    overrides = {**SMALL, "model": {"max_iter": 60}} if name == "toy.yaml" else dict(SMALL)
    return load_config(f"configs/{name}", {**overrides, **extra})


@pytest.fixture(scope="module")
def result():
    return run(small_config())


def test_run_reports_every_section(result):
    mx = result.metrics
    assert mx["data"]["rows"] == 4000
    assert set(mx["test"]["scores"]["raw"]) == {
        "pr_auc",
        "roc_auc",
        "recall_at_fpr@0.01",
        "brier",
        "log_loss",
        "ece",
    }
    assert mx["split"]["train"]["to"] < mx["split"]["calibration"]["from"]
    assert (
        mx["test"]["decision"]["chosen"]["tp"] + mx["test"]["decision"]["chosen"]["fn"]
        == (mx["split"]["test"]["positives"])
    )
    assert mx["test"]["capacity"]["n"] == 5
    assert mx["test"]["per_period"]


def test_calibration_improves_brier_on_test(result):
    scores = result.metrics["test"]["scores"]
    assert scores["calibrated"]["brier"] <= scores["raw"]["brier"]


def test_write_run_outputs(result, tmp_path):
    out = write_run(result, tmp_path / "run")
    assert json.loads((out / "metrics.json").read_text())["name"] == "toy-hgb"
    report = (out / "report.md").read_text()
    for heading in ["## Split", "## Scores on the test slice", "## Decision", "## Reliability"]:
        assert heading in report
    card = (out / "model_card.md").read_text()
    for heading in ["## Summary", "## Training data", "## Evaluation", "## Limitations & risks"]:
        assert heading in card
    assert yaml.safe_load((out / "config.yaml").read_text())["schema"]["target"] == "is_fraud"
    bundle = joblib.load(out / "model.joblib")
    assert set(bundle) == {"model", "calibrator", "rule", "columns"}


def test_every_committed_config_runs_on_small_data():
    for name in ["baseline.yaml", "capacity.yaml"]:
        mx = run(small_config(name)).metrics
        assert mx["test"]["scores"]["calibrated"]["pr_auc"] > mx["data"]["positive_rate"]


def test_undersampling_drops_rows_from_fitting_only():
    mx = run(small_config(imbalance={"impl": "undersample", "ratio": 3})).metrics
    train = mx["split"]["train"]
    assert train["fitted_rows"] == 4 * train["positives"] < train["rows"]


def test_bootstrap_intervals_reach_the_report(tmp_path):
    result = run(small_config(evaluation={"bootstrap": 50}, explain={"impl": "none"}))
    t = result.metrics["test"]
    lo, hi = t["intervals"]["pr_auc"]
    assert lo <= t["scores"]["calibrated"]["pr_auc"] <= hi
    lo, hi = t["intervals"]["total_cost"]
    assert lo <= t["decision"]["chosen"]["total_cost"] <= hi
    report = (write_run(result, tmp_path) / "report.md").read_text()
    assert "95% interval" in report


def test_bootstrap_can_be_switched_off():
    result = run(small_config(evaluation={"bootstrap": 0}, explain={"impl": "none"}))
    assert "intervals" not in result.metrics["test"]


def test_explanations_reach_the_report(tmp_path):
    result = run(small_config(explain={"impl": "permutation", "n_repeats": 1}))
    importance = result.metrics["explain"]["importance"]
    assert {r["feature"] for r in importance} == set(result.columns)
    report = (write_run(result, tmp_path) / "report.md").read_text()
    assert "## Explanations" in report


def test_undersampling_works_with_a_model_that_takes_no_weights():
    class NoWeights:
        def __init__(self, inner):
            self.inner = inner

        def fit(self, X, y, sample_weight=None):
            assert sample_weight is None
            self.inner.fit(X, y)
            return self

        def predict_proba(self, X):
            return self.inner.predict_proba(X)

    from tabkit.core.registry import MODELS

    @MODELS.register("needs_no_weights")
    def needs_no_weights(params, numeric, categorical, seed=0):
        return NoWeights(
            MODELS.create({"impl": "logreg"}, numeric=numeric, categorical=categorical)
        )

    config = small_config(
        model={"impl": "needs_no_weights"}, imbalance={"impl": "undersample", "ratio": 3}
    )
    assert run(config).metrics["split"]["train"]["fitted_rows"] > 0


def test_pipeline_refuses_random_split_on_time_data():
    with pytest.raises(LeakageError):
        run(small_config(split={"impl": "random"}))


def test_comparison_table(result):
    text = render_comparison([result.metrics, result.metrics])
    assert text.count("| toy-hgb |") == 4
    assert "Brier score before and after calibration" in text


def test_feature_and_calibration_params_are_recorded(result):
    p = result.metrics["pipeline"]
    assert p["features"]["windows"] == ["1h", "24h", "7D"]
    assert p["calibration"] == {"impl": "isotonic"}
