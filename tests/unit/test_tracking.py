import sys
import types

import pytest

from tabkit.tracking import log_to_mlflow

METRICS = {
    "name": "demo",
    "data": {"hash": "abc"},
    "pipeline": {"model": {"impl": "hgb", "max_iter": 50}, "calibration": "isotonic"},
    "test": {
        "scores": {"calibrated": {"pr_auc": 0.6, "recall_at_fpr@0.01": 0.5}},
        "decision": {"chosen": {"total_cost": 120.0}},
    },
}


class StandIn(types.SimpleNamespace):
    def __init__(self):
        super().__init__(calls=[])

    def set_experiment(self, name):
        self.calls.append(("experiment", name))

    def start_run(self, run_name):
        self.calls.append(("run", run_name))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def log_params(self, params):
        self.calls.append(("params", params))

    def log_metrics(self, metrics):
        self.calls.append(("metrics", metrics))

    def log_artifacts(self, path):
        self.calls.append(("artifacts", path))


def test_logs_params_metrics_and_the_run_folder(monkeypatch, tmp_path):
    fake = StandIn()
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    log_to_mlflow(METRICS, tmp_path, experiment="tabkit")
    calls = dict(fake.calls)
    assert calls["experiment"] == "tabkit" and calls["run"] == "demo"
    assert calls["params"]["model.max_iter"] == 50
    assert calls["params"]["data_hash"] == "abc"
    assert calls["metrics"] == {"pr_auc": 0.6, "recall_at_fpr_0.01": 0.5, "total_cost": 120.0}
    assert calls["artifacts"] == str(tmp_path)


def test_missing_mlflow_names_the_extra(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError, match="--extra mlflow"):
        log_to_mlflow(METRICS, tmp_path)
