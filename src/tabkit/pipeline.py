"""Runs one config end to end: data -> features -> split -> model -> calibration -> threshold -> metrics."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from tabkit import metrics as m
from tabkit.config import PipelineConfig
from tabkit.core.registry import (
    CALIBRATION,
    DATASETS,
    EXPLAIN,
    FEATURES,
    IMBALANCE,
    METRICS,
    MODELS,
    SPLITS,
    THRESHOLDS,
)
from tabkit.core.schema import Features, Split
from tabkit.core.stages import Calibrator, Model, ThresholdRule
from tabkit.data.validate import validate
from tabkit.split import check_temporal_order


@dataclass
class RunResult:
    config: PipelineConfig
    metrics: dict[str, Any]
    model: Model
    calibrator: Calibrator
    rule: ThresholdRule
    columns: list[str]


def fingerprint(frame: pd.DataFrame) -> str:
    """Content hash of the validated data, recorded so a run can be traced to its input."""
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()[:16]


def slice_info(frame: pd.DataFrame, target: str, time: str | None) -> dict[str, Any]:
    info: dict[str, Any] = {"rows": len(frame), "positives": int(frame[target].sum())}
    if time and len(frame):
        info["from"], info["to"] = str(frame[time].min()), str(frame[time].max())
    return info


@dataclass
class Fitted:
    model: Model
    calibrator: Calibrator
    rule: ThresholdRule
    fitted_rows: int
    test: dict[str, Any]


def prepare(config: PipelineConfig) -> tuple[pd.DataFrame, Features]:
    """Load, validate and featurise the dataset of a config."""
    frame = validate(DATASETS.create(config.dataset).load(), config.data_schema)
    return frame, FEATURES.create(config.features).transform(frame, config.data_schema)


def fit_and_score(config: PipelineConfig, feats: Features, split: Split) -> Fitted:
    """Fit on train, calibrate and choose the threshold on calibration, score on test."""
    schema, ev = config.data_schema, config.evaluation

    def y(part: pd.DataFrame) -> np.ndarray:
        return part[schema.target].to_numpy()

    train = split.train
    weights = IMBALANCE.create(config.imbalance).weights(y(train))
    if weights is not None:
        kept = weights > 0
        train, weights = train[kept], weights[kept]
    model = MODELS.create(
        config.model, numeric=feats.numeric, categorical=feats.categorical, seed=config.seed
    ).fit(train, y(train), weights)

    raw_cal = model.predict_proba(split.calibration) if len(split.calibration) else np.array([])
    raw_test = model.predict_proba(split.test)
    calibrator = CALIBRATION.create(config.calibration).fit(raw_cal, y(split.calibration))
    cal_scores, test_scores = calibrator.transform(raw_cal), calibrator.transform(raw_test)
    rule = THRESHOLDS.create(
        config.threshold, costs=ev.costs, capacity=ev.capacity, time=schema.time
    ).fit(cal_scores, y(split.calibration), split.calibration)

    y_test = y(split.test)
    scores = {"raw": {}, "calibrated": {}}
    for spec in config.metrics:
        fn, label = METRICS.create(spec), m.metric_label(spec.impl, spec.params)
        scores["raw"][label] = fn(y_test, raw_test)
        scores["calibrated"][label] = fn(y_test, test_scores)

    test: dict[str, Any] = {
        "scores": scores,
        "decision": {
            "rule": rule.describe(),
            "chosen": m.decision_summary(y_test, rule.decide(test_scores, split.test), ev.costs),
            "raw_0_5": m.decision_summary(y_test, raw_test >= 0.5, ev.costs),
        },
        "reliability": {
            "raw": m.reliability_table(y_test, raw_test, ev.reliability_bins),
            "calibrated": m.reliability_table(y_test, test_scores, ev.reliability_bins),
        },
    }
    if schema.time:
        times = split.test[schema.time]
        test["capacity"] = m.precision_at_n(
            y_test, test_scores, times, ev.capacity.n, ev.capacity.period
        )
        test["per_period"] = m.per_period_pr_auc(y_test, test_scores, times, ev.stability_period)
    return Fitted(model, calibrator, rule, len(train), test)


def run(config: PipelineConfig) -> RunResult:
    started = perf_counter()
    schema = config.data_schema
    frame, feats = prepare(config)
    splitter = SPLITS.create(config.split)
    split = splitter.split(feats.frame, schema)
    if schema.time and splitter.respects_time:
        check_temporal_order(split, schema.time)
    fitted = fit_and_score(config, feats, split)
    explained = EXPLAIN.create(config.explain).explain(
        fitted.model, split.test, split.test[schema.target].to_numpy(), feats.columns
    )

    metrics = {
        "name": config.name,
        "description": config.description,
        "data": {
            "rows": len(frame),
            "positives": int(frame[schema.target].sum()),
            "positive_rate": float(frame[schema.target].mean()),
            "hash": fingerprint(frame),
            "dataset": config.dataset.model_dump(),
        },
        "features": {"numeric": feats.numeric, "categorical": feats.categorical},
        "split": {
            "impl": config.split.impl,
            "train": {
                **slice_info(split.train, schema.target, schema.time),
                "fitted_rows": fitted.fitted_rows,
            },
            "calibration": slice_info(split.calibration, schema.target, schema.time),
            "test": slice_info(split.test, schema.target, schema.time),
            "notes": split.notes,
        },
        "pipeline": {
            "features": config.features.impl,
            "model": config.model.model_dump(),
            "imbalance": config.imbalance.model_dump(),
            "calibration": config.calibration.impl,
            "threshold": config.threshold.model_dump(),
        },
        "costs": config.evaluation.costs.model_dump(),
        "test": fitted.test,
        **({"explain": explained} if explained else {}),
        "seconds": round(perf_counter() - started, 2),
    }
    return RunResult(config, metrics, fitted.model, fitted.calibrator, fitted.rule, feats.columns)
