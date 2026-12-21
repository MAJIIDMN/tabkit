# Architecture

tabkit runs one config through a fixed sequence of stages. The sequence lives in
`src/tabkit/pipeline.py`; each stage implementation is looked up by name in a registry
(`src/tabkit/core/registry.py`), so the pipeline has no `if model == ...` branches.

## Run order

1. **dataset** `load() -> DataFrame`, then `validate(frame, schema)` checks required columns, a
   binary target with both classes, parseable times (stored as naive UTC) and numeric columns, and
   reports every problem in one `SchemaError`.
2. **features** `transform(frame, schema) -> Features` adds columns and returns the numeric and
   categorical lists the model may use.
3. **split** `split(frame, schema) -> Split(train, calibration, test)`. When the schema has a time
   column and the splitter has `respects_time = True`, the pipeline also runs
   `check_temporal_order`.
4. **imbalance** `weights(y_train) -> array | None`, passed to the model as sample weights.
5. **model** `fit(X, y, sample_weight)`, `predict_proba(X) -> P(y=1)`. Built-ins are scikit-learn
   pipelines, so preprocessing is fit on the training slice only.
6. **calibration** `fit(raw_scores_cal, y_cal)`, `transform(scores)`.
7. **threshold** `fit(scores_cal, y_cal, frame_cal)`, `decide(scores, frame) -> bool flags`.
8. **metrics** on the test slice: each configured score metric on raw and calibrated scores, the
   decision summary for the chosen rule and for 0.5 on raw scores, precision@N per period, the
   reliability tables and PR-AUC per period.
9. **report** writes `metrics.json`, `report.md`, `model_card.md`, `config.yaml` and
   `model.joblib` (model, calibrator, threshold rule, column list).

## Leakage rules

| Rule | Where | Test |
|---|---|---|
| A random split on data with a time column raises `LeakageError` unless `allow_leakage: true`, and then warns | `split.RandomSplit` | `tests/unit/test_split.py` |
| Train ends before calibration starts, calibration ends before test starts | `split.check_temporal_order` | `tests/unit/test_split.py` |
| The temporal holdout cuts at timestamps, so rows sharing a timestamp stay in one slice | `split.TemporalHoldout` | `tests/unit/test_split.py` |
| Window features see only rows of the same entity with a strictly earlier timestamp (left-closed windows) | `features.WindowFeatures` | hand-computed example, shuffle invariance, future-edit invariance in `tests/unit/test_features.py` |
| Encoders, scalers and class weights use the training slice only | `models`, `pipeline` | `tests/unit/test_models.py` |
| Calibration and thresholds are fit on the calibration slice, reported on the test slice | `pipeline.run` | `tests/integration/test_pipeline.py` |

Window features are computed once over the full time-sorted frame. This is deliberate: a test row
keeps its real history from the training period, as it would in production, and the left-closed
window keeps the future out.

## Adding a stage

Write a factory that takes a pydantic params model (plus the dependencies the pipeline passes) and
returns an object that satisfies the protocol in `src/tabkit/core/stages.py`. Register it with the
matching registry and list the module under `plugins:` in the config. Dependencies passed today:

| Registry | Keyword arguments |
|---|---|
| `MODELS` | `numeric`, `categorical`, `seed` |
| `THRESHOLDS` | `costs`, `capacity`, `time` (accept `**_` for the ones you do not use) |
| others | none |

The first line of the factory's docstring is what `tabkit stages` prints.
