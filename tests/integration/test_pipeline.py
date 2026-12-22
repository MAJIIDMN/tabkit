import json

import joblib
import pytest
import yaml

from tabkit.config import load_config
from tabkit.pipeline import run
from tabkit.report import render_comparison, write_run
from tabkit.split import LeakageError

SMALL = {"dataset": {"impl": "synthetic", "n_rows": 4000, "n_entities": 200, "seed": 0}}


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


def test_saved_bundle_scores_new_rows(result, tmp_path):
    from tabkit.core.registry import FEATURES
    from tabkit.data.synthetic import make_transactions
    from tabkit.data.validate import validate

    cfg = result.config
    bundle = joblib.load(write_run(result, tmp_path / "r") / "model.joblib")
    fresh = validate(make_transactions(n_rows=500, seed=9), cfg.data_schema)
    frame = FEATURES.create(cfg.features).transform(fresh, cfg.data_schema).frame
    prob = bundle["calibrator"].transform(bundle["model"].predict_proba(frame))
    assert len(bundle["rule"].decide(prob, frame)) == 500


def test_every_committed_config_runs_on_small_data():
    for name in ["baseline.yaml", "capacity.yaml"]:
        mx = run(small_config(name)).metrics
        assert mx["test"]["scores"]["calibrated"]["pr_auc"] > mx["data"]["positive_rate"]


def test_undersampling_drops_rows_from_fitting_only():
    mx = run(small_config(imbalance={"impl": "undersample", "ratio": 3})).metrics
    train = mx["split"]["train"]
    assert train["fitted_rows"] == 4 * train["positives"] < train["rows"]


def test_pipeline_refuses_random_split_on_time_data():
    with pytest.raises(LeakageError):
        run(small_config(split={"impl": "random"}))


def test_comparison_table(result):
    text = render_comparison([result.metrics, result.metrics])
    assert text.count("| toy-hgb |") == 4
    assert "Brier score before and after calibration" in text
