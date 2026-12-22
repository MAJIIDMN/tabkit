"""Optional MLflow logging of a saved run (`tabkit train --mlflow`, needs the `mlflow` extra)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else k, v, out)
    else:
        out[prefix] = value


def log_to_mlflow(metrics: dict[str, Any], run_dir: Path, experiment: str = "tabkit") -> None:
    """Log pipeline params, calibrated test scores, total cost and the run folder as artifacts.

    MLflow reads its tracking URI from MLFLOW_TRACKING_URI (default: a local ./mlruns folder).
    """
    try:
        import mlflow
    except ImportError as e:
        raise ImportError("MLflow logging needs mlflow: uv sync --extra mlflow") from e
    params: dict[str, Any] = {"data_hash": metrics["data"]["hash"]}
    _flatten("", metrics["pipeline"], params)
    params = {k.removesuffix(".impl"): v for k, v in params.items()}
    test = metrics["test"]
    scores = {
        re.sub(r"[^\w./ -]", "_", k): v
        for k, v in test["scores"]["calibrated"].items()
        if v is not None
    }
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=metrics["name"]):
        mlflow.log_params(params)
        mlflow.log_metrics({**scores, "total_cost": test["decision"]["chosen"]["total_cost"]})
        mlflow.log_artifacts(str(run_dir))
